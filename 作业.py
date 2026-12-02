from langgraph.graph import StateGraph, START, END
from typing import TypedDict,Annotated
from langgraph.checkpoint.memory import MemorySaver #记忆储存器
from langgraph.graph.message import add_messages#添加消息
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage #三种消息类型
from langchain_core.tools import tool#装饰器
from langchain_openai import ChatOpenAI#聊天模型
from langgraph.prebuilt import ToolNode#工具节点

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
        
class State(TypedDict):
    messages: Annotated[list, add_messages]#声明这个字段是列表，并且追加合并


model = ChatOpenAI(
    model="qwen3.5:4b",
    api_key="sk-ws-H.XDMHYIE.cZDL.MEYCIQC-L2wL9pNNiogCoWU9JQxkR-erjWbUuH_JIeOKTXz3NAIhAPzDFPYDniB01K56pbgHtFWf_UePuUd4nSlBlbpriOQp",
    base_url="http://127.0.0.1:11434/v1",
)
#绑定工具
model_with_tools = model.bind_tools(tools)

#模型思考节点
def chatbot(state: State):
    res = model_with_tools.invoke(state["messages"])
    return {"messages":[res]}

#分支路由：只判断，返回节点名字字符串
def route_chatbot(state: State):
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        return "tools"
    else:
        return END

#构图
graph = StateGraph(State) 
graph.add_node("chatbot", chatbot)

graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chatbot")
#条件边，实现分支
graph.add_conditional_edges("chatbot", route_chatbot, ["tools", END])
#工具跑完回到chatbot
graph.add_edge("tools", "chatbot")

#记忆
checkpointer = MemorySaver()   
compiled = graph.compile(checkpointer=checkpointer)

#线程配置，记忆依靠thread_id
config = {
    "configurable":{
        "thread_id": "user-001"
    }
}

# 生成流程图，如果png报错，就注释掉这一段
graph_png = compiled.get_graph().draw_mermaid_png()
with open("graph.png", "wb") as f:
    f.write(graph_png)

#对话循环
while True:
    user_input = input("\n你说：")
    if user_input == "exit":
        break
    res = compiled.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)
    print("机器人：", res["messages"][-1].content)
