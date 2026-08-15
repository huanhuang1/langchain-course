# 深入理解 Agent Loop：LangChain 与原生 Function Calling

这份文档解释下面两个文件为什么同时存在：

- [`1_agent_loop_langchain_tool_calling.py`](1_agent_loop_langchain_tool_calling.py)
- [`2_agent_loop_raw_function_calling.py`](2_agent_loop_raw_function_calling.py)

它们不是两种不同的 Agent 智能，也不是在解决两个不同的问题。它们使用相同的模型、
相同的工具、相同的 Prompt 和相同的用户问题，实现的也是同一个 Agent Loop。

它们真正想说明的是：

> Agent 并不神秘，本质上就是“调用模型、选择工具、执行工具、把结果交回模型、继续循环”。
> LangChain 帮我们封装的是工具 Schema、消息格式、模型适配和工具调用管道。

## 示例任务

两个文件都要求购物助手回答：

```text
What is the price of a laptop after applying a gold discount?
```

它们提供两个工具：

```python
get_product_price(product)
apply_discount(price, discount_tier)
```

示例数据是：

```text
Laptop price: $1299.99
Gold discount: 23%
```

正确流程必须是：

```text
查询 laptop 价格
    ↓
得到 1299.99
    ↓
应用 gold 折扣
    ↓
1299.99 × (1 - 23%) = 1000.99
    ↓
返回最终答案
```

折扣比例故意使用不容易猜到的 23%，Prompt 也明确禁止模型自己猜价格或计算折扣。
这样可以迫使模型真正使用工具，而不是依靠训练数据或心算直接生成答案。

## 两个文件共有的 Agent Loop

两个实现都在运行下面的循环：

```mermaid
flowchart TD
    Q[用户问题] --> M[调用 LLM]
    M --> D{LLM 返回 Tool Call 吗?}
    D -- 否 --> A[最终答案]
    D -- 是 --> T[找到并执行 Tool]
    T --> O[把 Tool Result 加入消息历史]
    O --> M
```

也可以把它写成伪代码：

```python
while True:
    ai_message = call_model(messages)

    if not ai_message.tool_calls:
        return ai_message.content

    tool_call = ai_message.tool_calls[0]
    observation = execute_tool(tool_call)

    messages.append(ai_message)
    messages.append(tool_result_message(observation))
```

这里最重要的事实是：

> LLM 只负责返回“想调用哪个工具以及参数是什么”，并不会亲自执行 Python 函数。
> 真正执行工具的是我们的 Python 程序。

## 三轮执行过程

### 第一轮：查询商品价格

模型第一次看到用户问题后，知道自己不能猜价格，因此返回类似的结构化 Tool Call：

```json
{
  "name": "get_product_price",
  "arguments": {
    "product": "laptop"
  }
}
```

Python 程序根据字符串 `get_product_price` 找到真正的函数并执行：

```python
get_product_price("laptop")
```

工具返回：

```text
1299.99
```

程序把模型刚才的 Tool Call 和工具返回的 `1299.99` 一起加入消息历史。

### 第二轮：应用折扣

模型第二次被调用时，会看到：

```text
用户问题：laptop 使用 gold 折扣后多少钱？
工具结果：laptop 原价是 1299.99
```

它现在返回第二个 Tool Call：

```json
{
  "name": "apply_discount",
  "arguments": {
    "price": 1299.99,
    "discount_tier": "gold"
  }
}
```

Python 执行：

```python
apply_discount(price=1299.99, discount_tier="gold")
```

得到：

```text
1000.99
```

程序再次把 Tool Call 和 Tool Result 加入消息历史。

### 第三轮：生成最终答案

模型第三次被调用时，已经拥有原价和折扣结果。它不再返回 Tool Call，而是返回：

```text
The laptop costs $1000.99 after applying the gold discount.
```

程序看到：

```python
if not tool_calls:
```

就知道 Agent 已经完成任务，可以退出循环。

## 文件 1：使用 LangChain 的 Tool Calling

文件：[`1_agent_loop_langchain_tool_calling.py`](1_agent_loop_langchain_tool_calling.py)

这个文件想回答：

> 使用 LangChain 时，LangChain 帮我们处理了什么？

### `@tool`：自动生成工具说明书

```python
@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
```

`@tool` 会读取：

- 函数名称 `get_product_price`
- 参数名称 `product`
- 参数类型 `str`
- 返回类型 `float`
- docstring 中的工具描述

然后自动生成模型能够理解的 JSON Schema。LLM 看不到 Python 函数内部的价格字典，
它看到的是类似下面的工具说明书：

```json
{
  "name": "get_product_price",
  "description": "Look up the price of a product in the catalog.",
  "parameters": {
    "type": "object",
    "properties": {
      "product": {"type": "string"}
    },
    "required": ["product"]
  }
}
```

### `init_chat_model()`：统一模型接口

```python
llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
```

当前模型是 `ollama:qwen3:1.7b`。LangChain 根据 `ollama:` 前缀选择 Ollama
适配器，并把不同提供商的消息与 Tool Call 格式转换成较统一的接口。

### `bind_tools()`：让模型知道有哪些工具

```python
llm_with_tools = llm.bind_tools(tools)
```

这一步会把 Tool Schema 交给模型，但不会执行工具。模型只能据此返回：

```text
我想调用 get_product_price，参数是 product="laptop"
```

真正的函数调用仍然由后面的 Python Agent Loop 完成。

### `tools_dict`：根据名字找到真正的工具

```python
tools_dict = {t.name: t for t in tools}
```

它生成类似的映射：

```python
{
    "get_product_price": get_product_price_tool,
    "apply_discount": apply_discount_tool,
}
```

模型只会返回工具名称字符串，程序必须使用这张映射表找到真正可执行的工具对象。

### `.invoke()`：带参数验证地执行工具

```python
observation = tool_to_use.invoke(tool_args)
```

LangChain Tool 的 `.invoke()` 会接收参数字典、验证参数并调用真正的 Python 函数。

### `ToolMessage`：把结果送回模型

```python
ToolMessage(
    content=str(observation),
    tool_call_id=tool_call_id,
)
```

`tool_call_id` 像订单号，告诉模型这个结果属于哪一次 Tool Call。模型下一轮会同时看到：

```text
AIMessage：我要调用 get_product_price
ToolMessage：对应结果是 1299.99
```

### 一个容易忽略的重点

这个文件虽然使用 LangChain，却没有调用高级的 `create_agent()`。它故意自己编写
`for` 循环，让你看见高级 Agent API 内部大致在做什么。

## 文件 2：不用 LangChain 的原生 Function Calling

文件：[`2_agent_loop_raw_function_calling.py`](2_agent_loop_raw_function_calling.py)

这个文件想回答：

> 拿掉 LangChain 后，同一个 Agent Loop 需要自己完成哪些工作？

### 普通 Python 函数

这里没有使用 `@tool`。`get_product_price` 和 `apply_discount` 只是普通函数。
`@traceable` 只负责让 LangSmith 记录运行过程，不会把函数变成 LangChain Tool。

### 手写 JSON Tool Schema

因为没有 `@tool`，代码必须手写 `tools_for_llm`：

```python
tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price...",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {"type": "string"}
                },
                "required": ["product"]
            }
        }
    }
]
```

因此 Raw 版本需要同时维护两份定义：

```text
真正的 Python 函数
+
给模型看的 JSON Schema
```

如果修改函数参数却忘记同步修改 Schema，运行时就可能出错。

### 直接调用 Ollama SDK

```python
response = ollama.chat(
    model=MODEL,
    tools=tools_for_llm,
    messages=messages,
)
```

这里绕过 LangChain，直接使用 Ollama 的接口。好处是更贴近底层，缺点是代码与
Ollama 的请求和响应格式绑定。换成 OpenAI 或 Anthropic 时，需要重新适配 SDK、
消息格式和 Tool Call 结构。

### 使用原始消息字典

LangChain 版本使用：

```python
SystemMessage(...)
HumanMessage(...)
ToolMessage(...)
```

Raw 版本使用：

```python
{"role": "system", "content": "..."}
{"role": "user", "content": "..."}
{"role": "tool", "content": "1299.99"}
```

本质相同，但 LangChain 用类型化对象统一了不同模型提供商的格式。

### 读取原始 Tool Call

LangChain 统一后的读取方式：

```python
tool_name = tool_call.get("name")
tool_args = tool_call.get("args", {})
```

Ollama 原始对象的读取方式：

```python
tool_name = tool_call.function.name
tool_args = tool_call.function.arguments
```

### 直接调用 Python 函数

```python
observation = tool_to_use(**tool_args)
```

如果：

```python
tool_args = {
    "price": 1299.99,
    "discount_tier": "gold",
}
```

那么：

```python
apply_discount(**tool_args)
```

等价于：

```python
apply_discount(price=1299.99, discount_tier="gold")
```

## 形象比喻：两家餐厅

可以把 Agent 想象成一家餐厅：

- 用户是顾客
- LLM 是服务员
- Tool Schema 是菜单
- Tool Call 是点菜单
- Python Tool 是厨房
- Tool Result 是做好的菜
- 最终答案是服务员向顾客说明结果

### 文件 1：有标准系统的连锁餐厅

LangChain 提供标准菜单、订单格式、订单编号、厨房调用方式和送餐消息。
你仍然控制餐厅的工作循环，但不需要设计每一种表格。

### 文件 2：自己开的小餐厅

你需要手写菜单 JSON、读取原始订单、根据名称找到厨房、调用厨师函数、组织
Tool Result 消息，并手动接入追踪。菜品没有变化，只是基础设施需要自己维护。

## 核心对比

| 工作 | 文件 1：LangChain | 文件 2：Raw Function Calling |
|---|---|---|
| 定义 Tool | `@tool` | 普通函数 |
| Tool Schema | 自动生成 | 手写 JSON |
| 模型调用 | `init_chat_model()` | `ollama.chat()` |
| 绑定工具 | `bind_tools()` | `tools=tools_for_llm` |
| 消息类型 | Message 类 | 普通字典 |
| 读取 Tool Call | 统一字典格式 | Ollama 对象属性 |
| 执行 Tool | `.invoke(args)` | `function(**args)` |
| 返回 Tool 结果 | `ToolMessage` | `{"role": "tool"}` |
| 更换提供商 | 相对容易 | 需要适配 SDK |
| 底层控制 | 较少 | 更多 |
| 代码量 | 较少 | 更多 |

## 两个教学用的安全设计

### 每轮只处理第一个 Tool Call

```python
tool_call = tool_calls[0]
```

即使模型一次返回多个 Tool Call，示例也只执行第一个。这样执行过程会清楚地表现为：

```text
Iteration 1：查询价格
Iteration 2：计算折扣
Iteration 3：最终回答
```

生产环境可能会处理或并行执行一轮中的多个 Tool Call。

### `MAX_ITERATIONS = 10`

这是 Agent 的安全带。如果模型一直调用工具、不肯返回最终答案，程序最多循环十次，
然后停止。否则一个错误的 Agent 可能无限循环并持续消耗计算资源。

## 这两个文件是不是 ReAct？

从思想上看，它们具有 ReAct 的形状：

```text
Reason → Action → Observation → Reason
```

但严格来说，这两个文件使用模型原生的结构化 Function Calling：

```json
{
  "name": "get_product_price",
  "arguments": {"product": "laptop"}
}
```

它们不是早期依靠普通文字格式的 ReAct：

```text
Thought: I need the product price
Action: get_product_price
Action Input: laptop
```

当前项目的 [`3_raw_react_prompt.py`](3_raw_react_prompt.py) 才展示原始文本 ReAct：
它把工具写进 Prompt，要求模型输出固定文本格式，再用正则表达式解析。

## 最终结论

文件 1 展示“使用 LangChain 的零件手写 Agent Loop”；文件 2 展示“拿掉 LangChain
之后，同一个 Agent Loop 的底层管道如何手写”。把它们并排阅读，你会发现 LangChain
隐藏的不是 AI 魔法，而是大量重复、容易出错、与模型提供商相关的工程细节。
