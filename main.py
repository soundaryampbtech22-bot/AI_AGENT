from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriver
model = OllamaLLM(model="llama3.2", temperature=0.7)

template = """
You are an expert in answering questions about campus policies.

Here is a question from a student: {question}

Provide a clear and accurate answer.
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

while True:
	print("\n\n-----------------------------")
	question = input("Enter your question about campus policies (or type 'exit' to quit): ")
	print("-----------------------------\n")
	if question.lower() == 'exit':
		break

	answer = retriver.invoke(question)

	result = chain.invoke({"answer":answer,"question": question})
	print("Answer:", result)