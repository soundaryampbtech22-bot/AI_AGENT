# app.py
import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriver  # uses your Chroma retriever

# --- Initialize LLM ---
model = OllamaLLM(model="llama3.2", temperature=0.7)

# --- Prompt Template ---
template = """
You are an expert in answering questions about campus policies.

Here is a question from a student: {question}

Provide a clear and accurate answer.
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

# --- Streamlit Page Setup ---
st.set_page_config(page_title="Campus Policy AI Assistant 🎓", layout="centered")
st.title("🎓 Campus Policy AI Assistant")
st.caption("Ask me anything about your institution's campus policies!")

# --- Session State for Memory ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Chat Interface ---
user_query = st.chat_input("Type your question about campus policies...")

if user_query:
    with st.chat_message("user"):
        st.markdown(user_query)

    # Get relevant docs from retriever
    retrieved_docs = retriver.invoke(user_query)

    # Pass retrieved info + question to LLM
    result = chain.invoke({
        "question": user_query,
        "answer": retrieved_docs
    })

    with st.chat_message("assistant"):
        st.markdown(result)

    # Store conversation
    st.session_state.chat_history.append(("user", user_query))
    st.session_state.chat_history.append(("assistant", result))

# --- Display Chat History ---
for role, msg in st.session_state.chat_history:
    with st.chat_message(role):
        st.markdown(msg)
