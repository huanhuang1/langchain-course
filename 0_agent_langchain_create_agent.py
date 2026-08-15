"""使用 LangChain 的高层 create_agent() API 实现购物 Agent。

这是日常开发中最简洁的写法。它和后面两个文件完成相同的任务，
但是 Agent Loop 完全由 LangChain 管理：

    模型思考 -> 选择 Tool -> 执行 Tool -> 读取结果 -> 再次思考 -> 最终答案

对照阅读顺序：

1. 先看本文件，理解使用 LangChain 时我们需要提供什么；
2. 再看 1_agent_loop_langchain_tool_calling.py，观察 Agent Loop 的代码；
3. 最后看 2_agent_loop_raw_function_calling.py，观察 LangChain 还隐藏了什么。
"""

from dotenv import load_dotenv

# 先读取 .env，让 LangSmith tracing 等配置在创建 Agent 前生效。
load_dotenv()

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

MODEL = "qwen3:1.7b"


# ======================== 第 1 部分：定义 Tools ========================
# @tool 会把普通 Python 函数包装成 LangChain Tool，并根据下面三项自动生成
# 模型能理解的 JSON Schema：函数名、类型注解、docstring。
@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(
        f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')"
    )
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# ======================== 第 2 部分：定义 Agent 规则 ========================
# system_prompt 决定 Agent 的角色和行动规则。
# Tool 告诉 Agent“能做什么”，System Prompt 告诉 Agent“应该怎样做”。
SYSTEM_PROMPT = """You are a helpful shopping assistant.
You have access to a product catalog tool and a discount tool.

STRICT RULES — you must follow these exactly:
1. NEVER guess or assume any product price. You MUST call
   get_product_price first to get the real price.
2. Only call apply_discount AFTER you have received a price from
   get_product_price. Pass the exact returned price.
3. NEVER calculate discounts yourself. Always use apply_discount.
4. If the user does not specify a discount tier, ask which tier to use.
"""


def build_agent():
    """创建并返回一个由 LangChain 管理循环的 Agent。"""

    # 创建本地 Ollama Chat Model。模型负责判断下一步应该调用哪个 Tool，
    # 但实际的 Python 函数执行由 LangChain Agent Runtime 完成。
    model = init_chat_model(f"ollama:{MODEL}", temperature=0)

    # 这是整个示例最关键的一行。
    # create_agent() 内部会替我们完成：
    #
    # 1. 把 @tool 生成的 Schema 绑定给模型；
    # 2. 把用户消息交给模型；
    # 3. 检查模型有没有返回 Tool Call；
    # 4. 根据工具名找到并执行相应 Tool；
    # 5. 把执行结果包装成 ToolMessage；
    # 6. 再次调用模型，直到模型给出最终答案。
    #
    # 因此这里看不到手写的 for 循环、tools_dict 或 messages.append()。
    return create_agent(
        model=model,
        tools=[get_product_price, apply_discount],
        system_prompt=SYSTEM_PROMPT,
    )


def run_agent(question: str) -> str:
    """向 Agent 提问，并从最终状态中取出回答。"""

    agent = build_agent()

    print(f"Question: {question}")
    print("=" * 60)

    # create_agent() 返回的是一个可运行的 LangGraph。
    # invoke() 的输入是初始状态，其中 messages 保存本次对话。
    # 调用开始后，LangChain 会在内部自动运行完整 Agent Loop。
    result = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question},
            ]
        }
    )

    # result 是 Agent 结束时的完整 State，里面包含用户消息、Tool Call、
    # ToolMessage 和最终 AIMessage。最后一条消息就是最终回答。
    final_answer = result["messages"][-1].content
    print(f"\nFinal Answer: {final_answer}")
    return final_answer


if __name__ == "__main__":
    # 你在终端里只会调用一次 invoke()，但内部仍然会经历：
    # 查询价格 -> 应用折扣 -> 组织最终答案。
    run_agent("What is the price of a laptop after applying a gold discount?")
