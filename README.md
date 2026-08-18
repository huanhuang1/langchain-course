# LangChain RAG Ingestion with Pinecone

This branch demonstrates the ingestion and retrieval parts of a RAG pipeline:

```text
mediumblog1.txt
    -> TextFileLoader (LangChain BaseLoader)
    -> LangChain Documents
    -> RecursiveCharacterTextSplitter
    -> OpenAIEmbeddings
    -> PineconeVectorStore
    -> Pinecone index

question
    -> OpenAIEmbeddings
    -> Pinecone Retriever
    -> relevant LangChain Documents
    -> ChatPromptTemplate
    -> ChatOpenAI
    -> StrOutputParser
    -> answer
```

## What the script does

[`ingestion.py`](ingestion.py) performs the following steps:

1. Loads `mediumblog1.txt` into LangChain `Document` objects with a small
   `BaseLoader` implementation.
2. Splits the documents into overlapping chunks.
3. Creates an OpenAI embedding for each chunk.
4. Creates a Pinecone serverless index when it does not exist.
5. Upserts the vectors, original text, and metadata into a namespace.

Chunk IDs are deterministic. Running the script again with unchanged content
updates the existing vectors instead of creating duplicate records.

## Setup

Install the locked dependencies:

```bash
uv sync
```

Copy the environment variable template:

```bash
cp .env.example .env
```

Add real values for `OPENAI_API_KEY` and `PINECONE_API_KEY` to `.env`.
The `.env` file is ignored by Git and must never be committed.

An OpenAI API account with available API credit is required. A ChatGPT
subscription does not include OpenAI API usage.

## Run ingestion

```bash
uv run python ingestion.py
```

Expected output resembles:

```text
Loading: mediumblog1.txt
Loaded 1 document(s)
Created 20 chunk(s) (size=1000, overlap=200)
Creating Pinecone index: langchain-course-rag
Ingested 20 vector(s) into index='langchain-course-rag', namespace='medium-blog'
```

The exact number of documents and chunks depends on the loader and content.

## Test retrieval

After ingestion has populated the index, ask a question with:

```bash
uv run python main.py "What is a vector database?"
```

You can also enter the question interactively:

```bash
uv run python main.py
```

[`main.py`](main.py) uses LangChain Expression Language (LCEL) to convert the
question into an embedding, retrieve relevant `Document` chunks from Pinecone,
place their text into a prompt, call `ChatOpenAI`, and parse the result into a
plain string. The chain is composed with LangChain's `|` operator.

## Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `SOURCE_FILE` | `mediumblog1.txt` | File to load |
| `CHUNK_SIZE` | `1000` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `200` | Target overlap between adjacent chunks |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `EMBEDDING_DIMENSION` | `1536` | Dimension used when creating a new index |
| `PINECONE_INDEX_NAME` | `langchain-course-rag` | Pinecone index |
| `PINECONE_NAMESPACE` | `medium-blog` | Logical partition within the index |
| `PINECONE_CLOUD` | `aws` | Serverless cloud provider |
| `PINECONE_REGION` | `us-east-1` | Serverless region |
| `RETRIEVER_TOP_K` | `3` | Number of chunks returned per query |
| `OPENAI_CHAT_MODEL` | `gpt-5-mini` | Chat model used to generate the RAG answer |

If the index already exists, the script uses that index's dimension when
creating OpenAI embeddings. Pinecone requires every vector in an index to have
the same dimension. Keep the embedding model unchanged after an index contains
data; equal dimensions do not guarantee that two models share a vector space.

For compatibility with the original course setup, `INDEX_NAME` is used when
`PINECONE_INDEX_NAME` is not set.

## Components

- **Document loader:** implements LangChain's `BaseLoader` interface and reads
  the UTF-8 source into `Document` format.
- **Text splitter:** divides long documents into retrievable chunks.
- **Embedding model:** converts each chunk into a numeric semantic vector.
- **Pinecone:** stores vectors and retrieves the closest chunks later.

`ingestion.py` builds the searchable knowledge base, while `main.py` runs a
complete LCEL RAG chain that retrieves context and passes it to a chat model.
