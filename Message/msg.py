

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage,AIMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

messages = [
    SystemMessage(content="You are a helpful MBBS Doctor."),
    HumanMessage(content="How to cure fever?")
]

response = model.invoke(messages)

# print(response)
print(response.content)