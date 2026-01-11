from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

chat_model=ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

class TopicRequest(BaseModel):
    topic:str=Field(description="The topic to be explained")
    length:int=Field(description="The length of the explanation in lines")


parser=PydanticOutputParser(pydantic_object=TopicRequest)

prompt=ChatPromptTemplate.from_messages(
    [
        {"system":"You are a helpful AI Assistant."},
        {"Human","Explain {topic} in {length} lines \n {format_instructions}"}
    ]
)

prompt=prompt.partial(format_instructions=parser.get_format_instructions())

chain=prompt | chat_model | parser
response=chain.invoke({"topic":"Quantum Computing","length":5})
print(response)


