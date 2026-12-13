from typing import Annotated
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langgraph.graph import END, START
from langgraph.graph.state import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langgraph.prebuilt import tools_condition
import os
from dotenv import load_dotenv
load_dotenv()

groq_api_key=os.getenv("GROQ_API_KEY")
langsmith_api_key=os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_PROJECT"]="Debugging"
llm=ChatGroq(model="qwen/qwen3.8-27b",groq_api_key=groq_api_key)

class State(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]
    
    # Graph wtih a tool call
from langchain_core.tools import tool

def make_tool_graph():
    # Graph with tool call
    @tool
    def add(a:float,b:float):
        """Add two number"""
        return a+b
    tools=[add]
    tool_node=ToolNode([add])

    llm_with_tools=llm.bind_tools([add])

    def call_llm_model(state:State):
        return {"messages":[llm_with_tools.invoke(state['messages'])]}

    builder=StateGraph(State)
    builder.add_node("tool_calling_llm",call_llm_model)
    builder.add_node("tools",ToolNode(tools))

    builder.add_edge(START,"tool_calling_llm")
    builder.add_conditional_edges(
        "tool_calling_llm",
        # if the latest message (result) from assistant is a tool call -> tools_condition route to tools
        # if the latest message (result) from assistant is not a tool call -> tools_condition route END
        tools_condition  
    )
    builder.add_edge("tools","tool_calling_llm")
    graph=builder.compile()
    return graph
    
tool_agent=make_tool_graph()