import os
import streamlit as st

from dotenv import load_dotenv

from src.helper import download_hugging_face_embeddings
from src.prompt import system_prompt

from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate


# -----------------------------------------
# Load environment variables
# -----------------------------------------

load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


# -----------------------------------------
# Streamlit page configuration
# -----------------------------------------

st.set_page_config(
    page_title="Medical Chatbot",
    page_icon="🩺",
    layout="centered"
)


# -----------------------------------------
# Load embeddings
# -----------------------------------------

embeddings = download_hugging_face_embeddings()


# -----------------------------------------
# Connect to existing Pinecone index
# -----------------------------------------

index_name = "medical-chatbot"

docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)


# -----------------------------------------
# Create Retriever
# -----------------------------------------

retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


# -----------------------------------------
# OpenAI model
# -----------------------------------------

chatModel = ChatOpenAI(
    model="gpt-4o"
)


# -----------------------------------------
# Prompt
# -----------------------------------------

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}")
    ]
)


# -----------------------------------------
# Create RAG Chain
# -----------------------------------------

question_answer_chain = create_stuff_documents_chain(
    chatModel,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)


# -----------------------------------------
# Streamlit UI
# -----------------------------------------

st.title("🩺 Medical Chatbot")

st.caption("Ask me anything about medical information")


# -----------------------------------------
# Initialize chat history
# -----------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! How can I help you?"
        }
    ]


# -----------------------------------------
# Display previous messages
# -----------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])


# -----------------------------------------
# User input
# -----------------------------------------

user_input = st.chat_input(
    "Type your message..."
)


# -----------------------------------------
# Process user question
# -----------------------------------------

if user_input:

    # Store user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    # Display user message
    with st.chat_message("user"):
        st.write(user_input)


    # Run RAG pipeline
    with st.spinner("Searching medical knowledge..."):

        response = rag_chain.invoke(
            {
                "input": user_input
            }
        )

        answer = response["answer"]


    # Store assistant response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )


    # Display assistant response
    with st.chat_message("assistant"):
        st.write(answer)