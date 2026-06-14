import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

## Langsmith Tracking
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Simple Q&A Chatbot With Groq"

## Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Please response to the user queries"),
    ("user", "Question:{question}")
])

def generate_response(question, model_name, temperature, max_tokens):
    llm = ChatGroq(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        groq_api_key=os.getenv("LANGCHAIN_API_KEY")
    )
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    answer = chain.invoke({'question': question})
    return answer

## Title
st.title("Enhanced Q&A Chatbot With Groq 🚀")

## Select Groq model
## Update your selection block to this:
llm = st.sidebar.selectbox(
    "Select Groq Model",
    [
        "llama-3.3-70b-versatile",   # Replaces the old llama3-70b
        "llama-3.1-8b-instant",      # Replaces the old llama3-8b
        "mixtral-8x7b-32768"
    ]
)

## Adjust response parameters
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("Max Tokens", min_value=50, max_value=1024, value=150)

## Main interface
st.write("Go ahead and ask any question")
user_input = st.text_input("You:")

if user_input:
    with st.spinner("Thinking..."):
        response = generate_response(user_input, llm, temperature, max_tokens)
        st.write(response)
else:
    st.write("Please provide the user input")

