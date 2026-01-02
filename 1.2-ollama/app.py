import os
from dotenv import load_dotenv 
import streamlit as st
from langchain_community.document_loaders import WebBaseLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.output_parsers import StrOutputParser


load_dotenv()


os.environ['HF_TOKEN']=os.getenv('HF_TOKEN')

# LangSmith Tracking
os.environ['LANGCHAIN_API_KEY']=os.getenv("LANGCHAIN_API_KEY")
os.environ['LANGCHAIN_TRACING_V2']='true'
os.environ['LANGCHAIN_PROJECT']=os.getenv('LANGCHAIN_PROJECT')


prompt=ChatPromptTemplate.from_messages([
    ('system','You are a helpful assistant. Please respond to the question asked.'),
    ('user',"Question:{question}")
])



st.title("Langchain Demo With MistralAI")
input_text=st.text_input('What question you have in mind?')



llm=ChatHuggingFace(
    llm=HuggingFaceEndpoint(
        model='mistralai/Mistral-7B-Instruct-v0.2'
    )
)

parser=StrOutputParser()
chain=prompt|llm|parser

if input_text:
    st.write(chain.invoke({'question':input_text}))
