"""使用 LangChain 的基础组件，手写一个完整的 Agent Loop。

这个文件没有使用 create_agent() 或 AgentExecutor，目的是让你直接看见：

1. 模型根据消息决定是否调用工具；
2. Python 程序根据工具名找到并执行函数；
3. 工具结果通过 ToolMessage 交回模型；
4. 模型再次思考，直到返回普通文字作为最终答案。

LangChain 在这里主要帮我们生成 Tool Schema、统一消息格式、校验工具参数，
但下面的 for 循环仍然是我们自己写的。
"""

from dotenv import load_dotenv

# 先读取 .env，后面创建模型和 LangSmith trace 时才能取得环境变量。
load_dotenv()

# init_chat_model 统一不同模型提供商的初始化方式。
from langchain.chat_models import init_chat_model
# @tool 把普通 Python 函数包装成模型能够理解的 LangChain Tool。
from langchain.tools import tool
# 这三种 Message 分别表示用户消息、系统指令和工具执行结果。
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

# Agent 的“安全带”：即使模型一直调用工具，也最多循环 10 次。
MAX_ITERATIONS = 10
# 本地 Ollama 模型。模型负责选择工具，但不负责执行 Python 函数。
MODEL = "qwen3:1.7b"


# --- Tools (LangChain @tool decorator) ---


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    # @tool 会根据函数名、类型注解和 docstring 自动生成 JSON Tool Schema。
    # 但真正执行时，运行的仍然是下面这段普通 Python 代码。
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    # 折扣比例故意不是常见整数，防止模型跳过工具直接猜答案。
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# --- Agent Loop ---


@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    # tools 是提供给模型的工具清单。bind_tools() 会读取每个工具的 Schema。
    tools = [get_product_price, apply_discount]

    # 模型返回的 Tool Call 只有工具名称字符串，例如 "get_product_price"。
    # 这张字典让 Python 能根据名称找到真正可执行的 LangChain Tool 对象。
    tools_dict = {t.name: t for t in tools}

    # "ollama:" 前缀告诉 LangChain 使用 ChatOllama 适配器。
    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)

    # bind_tools() 只是把工具名称、描述和参数 Schema 告诉模型。
    # 它不会执行工具；真正的执行发生在后面的 tool_to_use.invoke()。
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    # messages 就是模型目前掌握的完整上下文。
    # 第一轮只有 SystemMessage 和 HumanMessage；后续每轮会继续加入
    # AIMessage（模型提出的 Tool Call）和 ToolMessage（工具执行结果）。
    messages = [
        SystemMessage(
            content=(
                # System Prompt 是业务规则：要求模型先查价格，再用折扣工具。
                # 这些规则避免模型猜价格、自己心算或擅自选择折扣等级。
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            )
        ),
        HumanMessage(content=question),
    ]

    # ======================== Agent Loop 开始 ========================
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        # 第 1 步：把截至目前的所有消息交给模型。
        # 模型可能返回结构化 Tool Call，也可能直接返回最终答案。
        ai_message = llm_with_tools.invoke(messages)

        # LangChain 把不同模型提供商的 Tool Call 统一成字典列表。
        # 常见结构：{"name": "工具名", "args": {...}, "id": "call_xxx"}
        tool_calls = ai_message.tool_calls

        # 第 2A 步：没有 Tool Call，说明模型认为信息已经足够。
        # ai_message.content 此时就是最终答案，Agent Loop 可以结束。
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        # 第 2B 步：模型要求调用工具。
        # 教学示例每轮只处理第一个 Tool Call，让“查价格 → 算折扣”的顺序清楚。
        # 生产环境中也可以处理或并行执行一轮里的多个 Tool Call。
        tool_call = tool_calls[0]

        # 从 LangChain 统一后的 Tool Call 字典中取出名称、参数和调用 ID。
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")

        # 第 3 步：根据模型返回的工具名，在注册表中查找真正的 Tool。
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        # 第 4 步：真正执行 Tool。
        # .invoke() 会验证参数，再调用底层 Python 函数。
        observation = tool_to_use.invoke(tool_args)

        print(f"  [Tool Result] {observation}")

        # 第 5 步：把本轮发生的事情写回消息历史。
        # ai_message 记录“模型请求了哪个工具”；ToolMessage 记录执行结果。
        messages.append(ai_message)
        messages.append(
            # tool_call_id 把结果和对应的 Tool Call 关联起来，像订单号一样。
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
        )

        # 回到循环顶部：模型下一轮会看到 Observation，并决定继续调用工具
        # 还是直接生成最终答案。

    # 超过最大次数仍未结束，说明 Agent 可能陷入了错误循环。
    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    # 预期三轮：查询 laptop 价格 → 应用 gold 折扣 → 返回 $1000.99。
    result = run_agent("What is the price of a laptop after applying a gold discount?")
