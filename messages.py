from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V3.2",
    task="text-generation",
    max_new_tokens=200,
    temperature=0.7,
    huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY")
)

model = ChatHuggingFace(llm=llm)

messages=[
    SystemMessage(content='You are a helpful AI Engineer'),
    HumanMessage(content='Tell me about LangChain all component with their functionality')
]

result = model.invoke(messages)

messages.append(AIMessage(content=result.content))

print(messages)
