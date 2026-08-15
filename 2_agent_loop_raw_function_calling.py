"""不使用 LangChain，直接用 Ollama SDK 手写同一个 Agent Loop。

这个文件和 1_agent_loop_langchain_tool_calling.py 做的是同一件事：

1. 模型根据消息决定是否调用工具；
2. Python 程序根据工具名找到并执行函数；
3. 程序把工具结果作为 tool 消息交回模型；
4. 模型再次思考，直到返回普通文字作为最终答案。

区别是：这里没有 @tool、bind_tools() 和 ToolMessage 帮忙，
所以 Tool Schema、工具分发和消息格式都需要我们自己处理。
"""

from dotenv import load_dotenv

# 读取 .env，使 Ollama/LangSmith 配置在后面的代码中可用。
load_dotenv()

# 直接使用 Ollama Python SDK，不经过 LangChain 的模型适配层。
import ollama
# @traceable 只负责把运行过程记录到 LangSmith，不会创建或执行 Tool。
from langsmith import traceable

# 防止模型不断要求调用工具而造成无限循环。
MAX_ITERATIONS = 10
# 与 LangChain 版本使用同一个本地模型，方便比较两种实现。
MODEL = "qwen3:1.7b"


# --- 普通 Python 函数：这里没有使用 LangChain 的 @tool ---


@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    # 这是一个普通 Python 函数；@traceable 只是记录调用过程。
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    # 模型不能直接执行这个函数；后面的 Agent Loop 必须主动调用它。
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


# ======================== 手写 Tool Schema ========================
# 模型看不到上面的 Python 函数本身。它只能看到下面这份 JSON“工具菜单”：
# - name：工具叫什么；
# - description：工具可以做什么；
# - parameters：调用工具时需要传入哪些参数。
#
# LangChain 版本中的 @tool 会根据函数名、类型注解和 docstring 自动生成这些内容；
# Raw 版本必须自己维护 Schema，并保证它和真实函数参数保持一致。
tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in the catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        # JSON Schema 告诉模型 product 必须是字符串。
                        "type": "string",
                        "description": "The product name, e.g. 'laptop', 'headphones', 'keyboard'",
                    },
                },
                # required 表示模型调用时不能漏掉 product。
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number", "description": "The original price"},
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier: 'bronze', 'silver', or 'gold'",
                    },
                },
                # 参数名必须和 apply_discount(price, discount_tier) 完全对应。
                "required": ["price", "discount_tier"],
            },
        },
    },
]


# Ollama 也可以在直接传入函数时自动生成 Schema，效果类似 LangChain 的 @tool：
#   tools_for_llm = [get_product_price, apply_discount]
# 但此时 docstring 最好遵守 Google docstring 格式，让 Ollama 能解析参数说明：
#   def get_product_price(product: str) -> float:
#       """Look up the price of a product in the catalog.
#
#       Args:
#           product: The product name, e.g. 'laptop', 'headphones', 'keyboard'.
#
#       Returns:
#           The price of the product, or 0 if not found.
#       """
# 这里保留手写 JSON，是为了让你看清楚 @tool 替我们隐藏了哪一层工作。

# --- 给原生 Ollama 调用添加 LangSmith trace ---
# LangChain 集成通常会自动记录模型调用；Raw SDK 需要主动加 @traceable。


@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(messages):
    # tools_for_llm 只是把 Tool Schema 告诉模型，ollama.chat() 不会替我们执行函数。
    return ollama.chat(model=MODEL, tools=tools_for_llm, messages=messages)


# --- Agent Loop ---


@traceable(name="Ollama Agent Loop")
def run_agent(question: str):
    # 模型返回的只有工具名字符串。这张“工具注册表”把名称映射到真正的函数。
    # LangChain 版本同样需要这个概念，只是保存的是 LangChain Tool 对象。
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount,
    }

    print(f"Question: {question}")
    print("=" * 60)

    # Raw SDK 使用普通字典表达消息，而不是 SystemMessage/HumanMessage。
    # role 告诉模型这条消息来自 system、user、assistant 还是 tool。
    messages = [
        {
            "role": "system",
            "content": (
                # 业务规则和 LangChain 版本完全相同，确保比较的是框架差异，
                # 而不是 Prompt 差异。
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
            ),
        },
        {"role": "user", "content": question},
    ]

    # ======================== Agent Loop 开始 ========================
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        # 第 1 步：将完整消息历史和 Tool Schema 直接发送给 Ollama。
        # 对应 LangChain 版本中的 llm_with_tools.invoke(messages)。
        response = ollama_chat_traced(messages=messages)
        ai_message = response.message

        # 第 2 步：自己读取 Ollama 原生响应中的 tool_calls。
        # 有内容表示模型想调用工具；为空表示模型准备直接回答。
        tool_calls = ai_message.tool_calls

        # 第 2A 步：没有 Tool Call，模型的 content 就是最终答案。
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        # 第 2B 步：模型要求调用工具。教学示例每轮只处理第一个调用，
        # 让“查价格 → 算折扣 → 最终回答”的时间顺序更容易观察。
        tool_call = tool_calls[0]

        # Ollama 原生对象使用属性访问；LangChain 统一格式使用字典访问：
        # Raw: tool_call.function.name
        # LangChain: tool_call.get("name")
        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments

        print(f"  [Tool Selected] {tool_name} with args: {tool_args}")

        # 第 3 步：根据模型给出的名称，找到本地真正可以运行的函数。
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        # 第 4 步：手动展开模型生成的参数，直接调用普通 Python 函数。
        # 例如 {"price": 1299.99, "discount_tier": "gold"}
        # 会变成 apply_discount(price=1299.99, discount_tier="gold")。
        # LangChain 版本则使用 tool_to_use.invoke(tool_args) 并附带参数校验。
        observation = tool_to_use(**tool_args)

        print(f"  [Tool Result] {observation}")

        # 第 5 步：把模型的 Tool Call 和执行结果都加入消息历史。
        # 如果只添加结果、不添加 ai_message，模型可能不知道这个结果
        # 是在回答它的哪一次工具请求。
        messages.append(ai_message)
        messages.append(
            {
                # Raw SDK 用普通字典构造 tool 消息；LangChain 使用 ToolMessage。
                "role": "tool",
                "content": str(observation),
            }
        )

        # 回到循环顶部：下一轮模型会读到 Observation，并决定继续调用工具
        # 还是输出最终答案。这就是 Agent 的“思考 → 行动 → 观察”循环。

    # 达到上限仍未返回最终答案，说明模型可能陷入重复工具调用。
    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    # 预期三轮：查询 laptop 价格 → 应用 gold 折扣 → 返回 $1000.99。
    result = run_agent("What is the price of a laptop after applying a gold discount?")
