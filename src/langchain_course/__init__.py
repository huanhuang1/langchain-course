from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()


def build_chain():
    """Create a simple Prompt -> Model -> Parser chain."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful teacher. Answer in english."),
            ("human", "Please explain: {question}"),
        ]
    )

    model = ChatOllama(model="gemma3:1b", temperature=0)
    parser = StrOutputParser()

    return prompt | model | parser


def main() -> None:
    question = input("Please input your question: ").strip()
    if not question:
        print("Question cannot be empty.")
        return

    chain = build_chain()
    answer = chain.invoke({"question": question})

    print(f"\nAI answer：\n{answer}")


if __name__ == "__main__":
    main()
