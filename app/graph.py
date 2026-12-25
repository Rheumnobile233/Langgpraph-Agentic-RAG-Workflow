from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode
import app.config as cfg
from app.tools import retrieve_blog_posts
from app.prompts import GRADE_PROMPT, REWRITE_PROMPT, GENERATE_PROMPT

response_model = ChatOpenAI(
   model = cfg.DEEPSEEK_MODEL,
   temperature = 0,
   openai_api_key = cfg.DEEPSEEK_API_KEY,
   openai_api_base = cfg.DEEPSEEK_BASE_URL,
)

grader_model = ChatOpenAI(
   model = cfg.DEEPSEEK_MODEL,
   temperature = 0,
   openai_api_key = cfg.DEEPSEEK_API_KEY,
   openai_api_base = cfg.DEEPSEEK_BASE_URL,
)

def generate_query_or_respond(state: MessagesState):
   response = response_model.bind_tools([retrieve_blog_posts]).invoke(state["messages"])
   return {"messages": [response]}

class GradeDocuments(BaseModel):
   binary_score:str = Field(description = "Relevance score: 'yes' if relevant, or 'no' if not relevant")

def grade_documents(state: MessagesState) -> Literal["generate_answer", "rewrite_question"]:
   question = state["messages"][0].content
   context = state["messages"][-1].content
   prompt = GRADE_PROMPT.format(question = question, context = context)
   response = grader_model.with_structured_output(GradeDocuments).invoke([{"role": "user", "content": prompt}])
   return "generate_answer" if response.binary_score == "yes" else "rewrite_question"

def rewrite_question(state: MessagesState):
   question = state["messages"][0].content
   prompt = REWRITE_PROMPT.format(question = question)
   response = response_model.invoke([{"role": "user", "content": prompt}])
   return {"messages": [HumanMessage(content = response.content)]}

def generete_answer(state: MessagesState):
   question = state["messages"][0].content
   context = state["messages"][-1].content
   prompt = GENERATE_PROMPT.format(question = question, context = context)
   response = response_model.invoke([{"role": "user", "content": prompt}])
   return {"messages": [response]}

workflow = StateGraph(MessagesState)

workflow.add_node("generate_query_or_respond", generate_query_or_respond)
workflow.add_node("retrieve", ToolNode([retrieve_blog_posts]))
workflow.add_node("rewrite_question", rewrite_question)
workflow.add_node("generate_answer", generete_answer)

def route_on_tool_calls(state: MessagesState):
   last_message = state["messages"][-1]
   return "tools" if getattr(last_message, "tool_calls", None) else END

workflow.add_edge(START, "generate_query_or_respond")
workflow.add_conditional_edges("generate_query_or_respond", route_on_tool_calls, {"tools": "retrieve", END: END})
workflow.add_conditional_edges("retrieve", grade_documents)
workflow.add_edge("generate_answer", END)
workflow.add_edge("rewrite_question", "generate_query_or_respond")

graph = workflow.compile()