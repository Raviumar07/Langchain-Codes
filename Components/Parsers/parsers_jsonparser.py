from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

chat_model=ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7
)

parser=JsonOutputParser()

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

response = chain.invoke({"name": "Tom Cruise"})

print(response)