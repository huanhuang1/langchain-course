# Simple LangChain Search Agent

This example uses `ChatOpenAI` and the `TavilySearch` LangChain tool to answer
questions that require current information from the web.

```text
User question -> Agent -> TavilySearch -> Web results -> Agent answer
```

## Configure API Keys

Add your OpenAI and Tavily API keys to the existing `.env` file in the project
root:

```dotenv
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-5-mini
TAVILY_API_KEY=your_tavily_api_key
```

The ChatGPT subscription and OpenAI API billing are separate. The API key needs
available API credits for the agent to call `ChatOpenAI`. Tavily also requires a
valid API key and available search usage.

## Run the Search Agent

```bash
uv run langchain-course
```

Ask a question such as:

```text
Ask a question: What are the latest major developments in AI agents?
```

The agent decides when fresh web information is needed, calls `tavily_search`,
and uses the returned snippets and URLs to write a sourced answer.

## Test Tavily Without OpenAI

The Tavily tool can be tested directly without spending OpenAI API credits:

```bash
uv run python -c "from dotenv import load_dotenv; load_dotenv(); from langchain_tavily import TavilySearch; print(TavilySearch(max_results=3).invoke({'query': 'latest LangChain news'}))"
```

## Enable LangSmith

LangSmith tracing is optional. The search agent works normally when tracing is
disabled.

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
