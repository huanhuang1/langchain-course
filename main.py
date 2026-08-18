"""Build a small RAG application with LangChain Expression Language (LCEL).

This script demonstrates the complete retrieval-and-generation flow:

    user question
        -> OpenAIEmbeddings
        -> Retriever
        -> Pinecone similarity search
        -> list[Document]
        -> PromptTemplate
        -> ChatOpenAI
        -> StrOutputParser
        -> final string answer

The LCEL pipe operator (|) passes each step's output to the next step.

Run with a command-line question:

    uv run python main.py "What is a vector database?"

Or run without an argument and type the question interactively:

    uv run python main.py
"""

from __future__ import annotations

import os
import sys
from operator import itemgetter

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

# Load API keys and project settings from .env.
load_dotenv()


# These values must point to the same index and namespace used by ingestion.py.
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME") or os.getenv(
    "INDEX_NAME", "langchain-course-rag"
)
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "medium-blog")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-5-mini")
TOP_K = int(os.getenv("RETRIEVER_TOP_K", "3"))


def validate_configuration() -> None:
    """Check the settings required for retrieval."""

    missing_keys = [
        key for key in ("OPENAI_API_KEY", "PINECONE_API_KEY") if not os.getenv(key)
    ]
    if missing_keys:
        joined_keys = ", ".join(missing_keys)
        raise RuntimeError(f"Missing required environment variable(s): {joined_keys}")

    if TOP_K <= 0:
        raise ValueError("RETRIEVER_TOP_K must be greater than 0")


def create_retriever() -> BaseRetriever:
    """Connect to Pinecone and expose it through LangChain's Retriever API."""

    pinecone_client = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    # Read the existing index dimension instead of guessing it. The question
    # vector must have exactly the same dimension as the stored vectors.
    index_description = pinecone_client.describe_index(PINECONE_INDEX_NAME)
    index = pinecone_client.Index(PINECONE_INDEX_NAME)

    # The query and the stored chunks must use the same embedding model. This
    # turns the user's natural-language question into a vector for comparison.
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        dimensions=index_description.dimension,
    )

    # PineconeVectorStore connects LangChain's Document/Embedding concepts to
    # the vectors, original chunk text, and metadata stored in Pinecone.
    vector_store = PineconeVectorStore(
        index=index,
        embedding=embeddings,
        namespace=PINECONE_NAMESPACE,
    )

    # as_retriever() gives the vector store LangChain's standard Retriever
    # interface. k controls how many of the closest chunks will be returned.
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )


def format_documents(documents: list[Document]) -> str:
    """Convert retrieved Documents into one context string for the prompt."""

    # Retriever returns list[Document], but the prompt needs ordinary text.
    # Keeping separators between chunks makes the context easier to read.
    return "\n\n--- Retrieved chunk ---\n\n".join(
        document.page_content for document in documents
    )


def create_retrieval_chain_with_lcel(
    retriever: BaseRetriever,
) -> Runnable[dict[str, str], str]:
    """Create a complete question -> retrieval -> answer LCEL chain.

    The returned chain is invoked with this input shape:

        {"question": "What is a vector database?"}

    LCEL automatically connects the output of every step to the next step.
    """

    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You answer questions using only the retrieved context below. "
                "If the answer is not present in the context, say that you do "
                "not know.\n\nRetrieved context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )

    llm = ChatOpenAI(model=CHAT_MODEL)

    # The input to this chain is a dictionary: {"question": "..."}.
    #
    # This first dictionary creates two parallel inputs for the prompt:
    #
    #   context:  take question -> Retriever -> list[Document] -> string
    #   question: take question unchanged
    #
    # After that, the | operator passes the prepared dictionary through:
    # PromptTemplate -> ChatOpenAI -> StrOutputParser.
    retrieval_chain = (
        {
            "context": itemgetter("question")
            | retriever
            | RunnableLambda(format_documents),
            "question": itemgetter("question"),
        }
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return retrieval_chain


def read_question() -> str:
    """Read a question from command-line arguments or interactive input."""

    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Please enter a question: ").strip()

    if not question:
        raise ValueError("The question cannot be empty")

    return question


def main() -> None:
    """Run the complete LCEL RAG chain and display its final answer."""

    validate_configuration()
    question = read_question()
    retriever = create_retriever()
    retrieval_chain = create_retrieval_chain_with_lcel(retriever)

    print(f"\nQuestion: {question}")
    print(
        f"Running LCEL RAG with model='{CHAT_MODEL}', "
        f"index='{PINECONE_INDEX_NAME}', "
        f"namespace='{PINECONE_NAMESPACE}', top_k={TOP_K} ..."
    )

    # The chain expects a dictionary because itemgetter("question") above reads
    # this key for both the Retriever branch and the Prompt question branch.
    answer = retrieval_chain.invoke({"question": question})

    print("\nAnswer:")
    print(answer)


if __name__ == "__main__":
    main()
