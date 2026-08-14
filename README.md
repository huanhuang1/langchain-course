# Simple LangChain Example

This example uses Ollama to run `gemma3:1b` locally and demonstrates a common
LangChain workflow:

```text
User question -> Prompt Template -> Chat Model -> Output Parser -> String answer
```

## Install Ollama

Install the macOS application from the [Ollama website](https://ollama.com/download/mac),
then download the model:

```bash
ollama pull gemma3:1b
```

Confirm that the model has been downloaded:

```bash
ollama list
```

If the terminal reports `ollama: command not found`, use the executable's full path:

```bash
/Applications/Ollama.app/Contents/Resources/ollama list
```

## Run the LangChain Example

```bash
uv run langchain-course
```

The program will ask you to enter a question, for example:

```text
Please input your question: What is a LangChain chain?
```

Data flow:

```text
Question -> ChatPromptTemplate -> ChatOllama -> StrOutputParser -> Answer
```

## Enable LangSmith

LangSmith tracing is optional. The local Ollama example works normally when
tracing is disabled.

1. Sign in to [LangSmith](https://smith.langchain.com/) and create an API key.
2. Open the existing `.env` file in the project root and add these variables:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=langchain-course
```

You can also refer to `.env.example`. Do not put a real API key in
`.env.example`. The `.env` file is ignored by Git and will not normally be
committed.

Run the program again:

```bash
uv run langchain-course
```

After the run finishes, open the `langchain-course` project in LangSmith to view
the chain's input, prompt, model call, output, and execution time. Tracing sends
questions, prompts, and answers to LangSmith, so do not enter passwords or other
sensitive information.
