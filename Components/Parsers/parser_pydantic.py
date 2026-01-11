from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv  

load_dotenv()

chat_model=ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7
)

class Person(BaseModel):
    name : str = Field(description="The name of the person")
    age : int = Field(description="The age of the person")
    birth_place : str = Field(description="The birth place of the person")
    latest_movie : str = Field(description="The latest movie of the person")


parser=PydanticOutputParser(pydantic_object=Person)

prompt=ChatPromptTemplate.from_messages(
    [
        {
            "system":"You are a helpful AI Assistant."
        },
        {
            "human":"Your task is to give me the age,birth place,latest movie of the {name} \n {format_instructions}"
        }
    ]
)


prompt=prompt.partial(format_instructions=parser.get_format_instructions())
chain=prompt | chat_model | parser
response=chain.invoke({"name": "Tom Cruise"})
print(response)