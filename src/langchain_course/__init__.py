import os

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, AuthenticationError, RateLimitError

from langchain_course.weather_tool import weather_tool

# 把项目根目录 .env 中的 OPENAI_API_KEY、OPENAI_MODEL 等变量加载到环境中。
load_dotenv()


def build_agent() -> AgentExecutor:
    """Create a simple OpenAI agent that can look up current weather."""
    # ChatOpenAI 是 Agent 的“大脑”。如果 .env 没有设置 OPENAI_MODEL，
    # 就默认使用 gpt-5-mini。
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-5-mini"))

    # ChatPromptTemplate 决定模型每次思考时能看到哪些消息。
    prompt = ChatPromptTemplate.from_messages(
        [
            # system 消息规定 Agent 的角色和使用工具的原则。
            (
                "system",
                "You are a helpful weather assistant. Use the "
                "get_current_weather tool whenever the user asks about current "
                "weather. Never invent current conditions. If the tool returns "
                "an error, explain it clearly.",
            ),
            # 调用 agent.invoke({"input": question}) 时，{input} 会被替换成
            # 用户真正输入的问题。
            ("human", "{input}"),
            # AgentExecutor 会把之前的 Tool Call 和 Tool 返回结果放在这里。
            # 模型第二次被调用时，就能通过 scratchpad 看到天气数据。
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    # tools 是允许 Agent 使用的工具清单。目前只有实时天气工具。
    tools = [weather_tool]

    # 这里创建的是“决策逻辑”：让模型看到工具的名称、描述和参数，
    # 从而决定什么时候调用 get_current_weather；它本身不会执行工具。
    agent = create_tool_calling_agent(model, tools, prompt)

    # AgentExecutor 是“运行引擎”：它执行模型选择的工具，把结果写入
    # agent_scratchpad，再次调用模型，直到模型返回最终答案。
    # tools 在这里再次传入，是为了让执行器拿到真正的 Python 函数。
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


def main() -> None:
    # 从终端读取用户问题，并去掉首尾空格。
    question = input("Ask about the current weather: ").strip()
    if not question:
        print("Question cannot be empty.")
        return

    # build_agent() 返回的是可以直接 invoke 的 AgentExecutor。
    agent = build_agent()
    try:
        # invoke 启动 Agent 循环：模型 -> Tool -> 模型 -> 最终答案。
        result = agent.invoke({"input": question})
    # 把常见的 OpenAI API 错误转换成容易理解的终端提示。
    except AuthenticationError:
        print("OpenAI rejected the API key. Check OPENAI_API_KEY in .env.")
        return
    except RateLimitError:
        print(
            "OpenAI API quota is unavailable. Add API credits or check your "
            "billing settings."
        )
        return
    except APIConnectionError:
        print("Could not connect to the OpenAI API. Check your network connection.")
        return

    # AgentExecutor 的返回值是字典，output 保存最终自然语言答案。
    print(f"\nAgent answer:\n{result['output']}")


if __name__ == "__main__":
    # 只有直接运行这个文件时才执行 main()；被其他文件 import 时不会执行。
    main()
