from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor


@tool
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b

llm=ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

prompt=ChatPromptTemplate.from_messages(
    [
        {"system":"You are a smart math assistant. Use tools when needed."},
        {"human":{input}}
    ]
)

agent=create_tool_calling_agent(
    llm=llm,
    tools=[add, multiply],
    prompt=prompt
)

agent_executor=AgentExecutor(agent=agent, tools=[add, multiply],verbose=True)

result = agent_executor.invoke({
    "input": "What is (5 + 3) * 4?"
})

print(result["output"])