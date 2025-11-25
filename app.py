from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage,AIMessage

import streamlit as st
import os
from dotenv import load_dotenv
load_dotenv()
groq_api_key=os.getenv("GROQ_API_KEY")


st.title("Conversational ChatBot")
user_input=st.chat_input("hey, What's on your mind today")

prompt=ChatPromptTemplate.from_messages([
    ("system","You are a friendly chatbot.Reply with correct answer in a friendly manner"),
     MessagesPlaceholder(variable_name="history"),
    ("human","{question}")
])

llm=ChatGroq(model="openai/gpt-oss-20b",groq_api_key=groq_api_key)
output_parser=StrOutputParser()
chain=prompt|llm|output_parser

if "store" not in st.session_state:
    st.session_state["store"] = {}

def get_session_history(session_id):
    store=st.session_state["store"]
    if session_id not in store:
        store[session_id]=ChatMessageHistory()
    return store[session_id]

chat_with_history=RunnableWithMessageHistory(chain,get_session_history,
                                             input_messages_key="question",
                                             history_messages_key="history")

if "session_id" not in st.session_state:
     st.session_state["session_id"]="user_session"

session_id=st.session_state["session_id"]
config = {"configurable":{"session_id":session_id}}

if user_input:
 response=chat_with_history.invoke({"question":user_input},
                                  config=config)

 st.write(user_input)
 st.write(response)