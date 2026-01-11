from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage

# 1. Define a tool
@tool
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b

# 2. Create LLM and bind tool
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
).bind_tools([add])

# 3. User query
user_input = "What is 15 + 27?"

# 4. First LLM call (decides tool)
response = llm.invoke(user_input)

# 5. Execute tool if requested
if response.tool_calls:
    tool_call = response.tool_calls[0]

    # Run tool
    tool_result = add.invoke(tool_call["args"])

    # Send tool result back to LLM
    tool_message = ToolMessage(
        content=str(tool_result),
        tool_call_id=tool_call["id"]
    )

    final_response = llm.invoke([response, tool_message])
    print(final_response.content)
else:
    print(response.content)
