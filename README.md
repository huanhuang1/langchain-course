# Simple LangChain Weather Agent

This example uses `ChatOpenAI` and a custom LangChain tool to answer questions
about current weather. The tool retrieves live data from Open-Meteo.

```text
User question -> Agent -> Weather tool -> Open-Meteo -> Agent answer
```

## Configure OpenAI

Add your OpenAI API key to the existing `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-5-mini
```

The ChatGPT subscription and OpenAI API billing are separate. The API key needs
available API credits for the agent to call `ChatOpenAI`.

## Run the Weather Agent

```bash
uv run langchain-course
```

Ask a question such as:

```text
Ask about the current weather: What is the weather in Austin, Texas?
```

The agent decides when to call `get_current_weather`. That tool first resolves
the city to coordinates, then requests current conditions from Open-Meteo.

## Test the Tool Without OpenAI

The weather tool can be tested directly without spending OpenAI API credits:

```bash
uv run python -c "from langchain_course.weather_tool import get_current_weather; print(get_current_weather('Austin, Texas'))"
```

## Enable LangSmith

LangSmith tracing is optional. The weather agent works normally when tracing is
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
