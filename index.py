# index.py
from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from vector import retriver  # your retriever from vector.py


# 1️⃣ Initialize Ollama model
llm = OllamaLLM(model="llama3.2", temperature=0.7)

# 2️⃣ Define prompt template with chat history placeholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that answers questions about campus policies."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# 3️⃣ Build the doc-combining chain
# 3️⃣-4️⃣ Create a RetrievalQA chain using LangChain's built-in "stuff" chain
retrieval_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriver,
    chain_type_kwargs={"prompt": prompt}
)
# 5️⃣ Initialize conversation memory
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

print("\n-----------------------------")
print("🎓 Campus Policy Chatbot (type 'exit' to quit)")
print("-----------------------------\n")

chat_history = []

# 6️⃣ Multi-turn chat loop
while True:
    query = input("You: ").strip()
    if query.lower() == "exit":
        print("👋 Goodbye!")
        break

    # Invoke the retrieval+LLM chain
    response = retrieval_chain.invoke({
        "input": query,
        "chat_history": chat_history
    })

    answer = response.get("answer") or response.get("output") or "No answer generated."
    print(f"\nAI: {answer}\n")

    chat_history.append(("human", query))
    chat_history.append(("ai", answer))
    print("-----------------------------\n")
