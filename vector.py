from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

# Load CSV safely
df = pd.read_csv('campus_policies.csv', quotechar='"', engine='python', on_bad_lines='skip')

# Initialize embeddings
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# Define persistent DB path
db_location = "./chroma_langchain_db"
add_docs = not os.path.exists(db_location)

if add_docs:
    documents = []
    ids = []

    # Create document objects from CSV
    for i, row in df.iterrows():
        content = f"Policy: {row['policy_title']}\nDescription: {row['policy_summary']}"
        metadata = {"policy_title": row['policy_title']}
        doc = Document(page_content=content, metadata=metadata)
        documents.append(doc)
        ids.append(str(i))

    # Create Chroma vector store and add documents
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=db_location
    )
    vector_store.add_documents(documents=documents, ids=ids)
else:
    # Load existing database if already created
    vector_store = Chroma(
        persist_directory=db_location,
        embedding_function=embeddings
    )

# Create retriever
retriver = vector_store.as_retriever(search_kwargs={"k": 3})
