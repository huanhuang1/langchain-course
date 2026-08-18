"""Load a document, split it, embed the chunks, and ingest them into Pinecone.

Pipeline:

    source file
        -> TextFileLoader (LangChain BaseLoader)
        -> LangChain Documents
        -> RecursiveCharacterTextSplitter
        -> smaller Document chunks
        -> OpenAIEmbeddings
        -> Pinecone vector database

Run with:

    uv run python ingestion.py
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

# 从项目根目录的 .env 读取 API keys 和可选配置。
# load_dotenv() 不会覆盖已经存在的系统环境变量。
load_dotenv()


# ======================== Configuration ========================

SOURCE_FILE = Path(os.getenv("SOURCE_FILE", "mediumblog1.txt"))

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME") or os.getenv(
    "INDEX_NAME", "langchain-course-rag"
)
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "medium-blog")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")

EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "1536"))

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))


class TextFileLoader(BaseLoader):
    """Minimal UTF-8 text loader that follows LangChain's BaseLoader API."""

    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path

    def lazy_load(self) -> Iterator[Document]:
        """Yield one Document while preserving its source as metadata."""

        yield Document(
            page_content=self.file_path.read_text(encoding="utf-8"),
            metadata={"source": str(self.file_path)},
        )


def validate_configuration() -> None:
    """Fail early with a useful error instead of exposing secret values."""

    missing_keys = [
        key for key in ("OPENAI_API_KEY", "PINECONE_API_KEY") if not os.getenv(key)
    ]
    if missing_keys:
        joined_keys = ", ".join(missing_keys)
        raise RuntimeError(f"Missing required environment variable(s): {joined_keys}")

    if not SOURCE_FILE.is_file():
        raise FileNotFoundError(f"Source file not found: {SOURCE_FILE}")

    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than 0")

    if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")


def load_documents(source_file: Path) -> list[Document]:
    """Load the source file into LangChain's standard Document format."""

    # Document Loader 负责读取文件内容，并返回带有 page_content 和 metadata
    # 的 LangChain Document。它还没有切分文本，也没有生成向量。
    loader = TextFileLoader(file_path=source_file)
    documents = loader.load()

    if not documents:
        raise ValueError(f"No content was loaded from {source_file}")

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Split long Documents into overlapping chunks for semantic retrieval."""

    # chunk_overlap 保留相邻 chunk 的部分上下文，减少重要句子刚好被切断
    # 时造成的信息损失。add_start_index 会把起始位置写入 metadata。
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("The text splitter did not produce any chunks")

    return chunks


def create_embeddings(dimensions: int) -> OpenAIEmbeddings:
    """Create the model that converts text into dense vectors."""

    # 文档 chunks 和未来的用户问题必须使用同一个 Embedding Model，
    # 否则它们不在同一个向量空间中，无法正确进行相似度比较。
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        dimensions=dimensions,
    )


def ensure_pinecone_index(client: Pinecone):
    """Return a ready index and the vector dimension it requires."""

    if PINECONE_INDEX_NAME not in client.list_indexes().names():
        print(f"Creating Pinecone index: {PINECONE_INDEX_NAME}")
        client.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=PINECONE_CLOUD,
                region=PINECONE_REGION,
            ),
        )

    description = client.describe_index(PINECONE_INDEX_NAME)
    if description.dimension != EMBEDDING_DIMENSION:
        print(
            f"Using existing index dimension {description.dimension} "
            f"instead of configured dimension {EMBEDDING_DIMENSION}"
        )

    # 返回 Pinecone data-plane client，后面由 PineconeVectorStore 使用它
    # 执行真正的 vector upsert。
    return client.Index(PINECONE_INDEX_NAME), description.dimension


def create_chunk_ids(chunks: list[Document]) -> list[str]:
    """Create deterministic IDs so rerunning ingestion does not add duplicates."""

    chunk_ids = []
    for chunk in chunks:
        source = str(chunk.metadata.get("source", SOURCE_FILE))
        start_index = str(chunk.metadata.get("start_index", ""))
        identity = f"{source}|{start_index}|{chunk.page_content}"
        chunk_ids.append(hashlib.sha256(identity.encode("utf-8")).hexdigest())

    return chunk_ids


def ingest_documents(chunks: list[Document]) -> list[str]:
    """Embed the chunks and upsert them into the configured Pinecone namespace."""

    pinecone_client = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    pinecone_index, index_dimension = ensure_pinecone_index(pinecone_client)
    embeddings = create_embeddings(dimensions=index_dimension)

    # PineconeVectorStore 是 LangChain 和 Pinecone 之间的适配层：
    # 1. 调用 embeddings.embed_documents() 生成 vectors；
    # 2. 将原始文字和 metadata 与 vectors 一起写进 Pinecone；
    # 3. 以后可以使用 similarity_search() 按语义检索。
    vector_store = PineconeVectorStore(
        index=pinecone_index,
        embedding=embeddings,
        namespace=PINECONE_NAMESPACE,
    )

    chunk_ids = create_chunk_ids(chunks)
    return vector_store.add_documents(documents=chunks, ids=chunk_ids)


def main() -> None:
    """Run the complete load -> split -> embed -> Pinecone pipeline."""

    validate_configuration()

    print(f"Loading: {SOURCE_FILE}")
    documents = load_documents(SOURCE_FILE)
    print(f"Loaded {len(documents)} document(s)")

    chunks = split_documents(documents)
    print(
        f"Created {len(chunks)} chunk(s) "
        f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
    )

    inserted_ids = ingest_documents(chunks)
    print(
        f"Ingested {len(inserted_ids)} vector(s) into "
        f"index='{PINECONE_INDEX_NAME}', namespace='{PINECONE_NAMESPACE}'"
    )


if __name__ == "__main__":
    main()
