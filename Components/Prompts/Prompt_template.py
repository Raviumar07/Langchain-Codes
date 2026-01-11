from langchain_core.prompts import PromptTemplate
from langchain_openai import OpenAI

llm=OpenAI(
    model="text-davinci-003",
    temperature=0.7
)

#Single Input Variable with basic promptTemplate
# prompt=PromptTemplate(
#     input_variables=["topic"],
#     template="Explain {topic} in 2 lines"
# )


#Multiple Input Varibale with basic promptTemplate
prompt=PromptTemplate(
    input_variables=["topic","length"],
    template="Explain {topic} in {length} lines"
)

response=llm.invoke(
    prompt.format(topic="machine learning", length=2)
)

print(response)