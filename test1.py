from langgraph.graph import StateGraph, START, END#画图，节点函数
from typing import TypedDict, Annotated#定义一个固定字段的字典类型，附加元数据
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages#添加消息
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode#工具执行器

# ---------------------- 1、定义真实工具 ----------------------
@tool
def add(a: int, b: int) -> int:
    """计算两个数字相加
    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a + b

@tool
def get_current_time() -> str:
    """获取当前系统时间"""
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

tools = [add, get_current_time]

# ---------------------- 2、状态定义 ----------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]   # 关键：add_messages 让消息「追加」而不是「覆盖」

# ---------------------- 3、节点函数 ----------------------
# chatbot节点：交给GPT自己思考，自主决定是否调用工具
llm = ChatOpenAI(
    model="qwen3.5:4b",                      # 改成你本地 Ollama 里已有的模型
    base_url="http://localhost:11434/v1",    # 指向 Ollama 的 OpenAI 兼容接口
    api_key="ollama",                        # Ollama 不校验，随便填个非空值
    temperature=0,
)
# 绑定工具给模型
llm_with_tools = llm.bind_tools(tools)
# 定义一个函数，将模型绑定给工具
def chatbot(state: State):# state: State
    resp = llm_with_tools.invoke(state["messages"])# 调用模型
    return {"messages": [resp]}# 返回结果

# tools节点：执行工具调用
def tool_node(state: State):
    tool_executor = ToolNode(tools)
    return tool_executor.invoke(state)

# ---------------------- 4、条件路由（分支判断） ----------------------
def route_chatbot(state: State):
    last_msg = state["messages"][-1]
    # 如果模型输出了工具调用，就走tools分支；没有就结束
    if last_msg.tool_calls:
        return "tools"
    else:
        return END

# ---------------------- 5、构图，和图片完全一致 ----------------------
graph = StateGraph(State)
graph.add_node("chatbot", chatbot)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chatbot")
# 条件边：chatbot 分出两条路 tools / END
graph.add_conditional_edges("chatbot", route_chatbot, ["tools", END])
# tools跑完回到chatbot继续思考
graph.add_edge("tools", "chatbot")

# 开启记忆，多轮对话保存历史
checkpointer = MemorySaver()#创建一个MemorySaver对象
compiled = graph.compile(checkpointer=checkpointer)

# ---------------------- 6、交互循环 ----------------------
config = {"configurable": {"thread_id": "user001"}}

# 画流程图代码
from IPython.display import Image
# 生成图片
graph_png = compiled.get_graph().draw_mermaid_png()
# 保存到本地文件
with open("graph.png", "wb") as f:
    f.write(graph_png)

while True:
    user_input = input("\n你说：")
    if user_input == "exit":
        break
    res = compiled.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)
    print("AI：", res["messages"][-1].content)
