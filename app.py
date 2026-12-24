from ollama import Client

client = Client(host="http://127.0.0.1:11434")
question = input("Ask a question: ")
reply = client.chat(
    model="gemma4:e2b",
    messages=[{"role": "user", "content": question}],
)
print(reply.message.content)
