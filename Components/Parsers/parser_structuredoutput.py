from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv

load_dotenv()

chat_model=ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7
)

schema=[
    ResponseSchema(name="age", description="The age of the person"),
    ResponseSchema(name="birth_place", description="The birth place of the person"),
    ResponseSchema(name="latest_movie", description="The latest movie of the person")
]

parser=StructuredOutputParser.from_response_schemas(schema)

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
print(response.content)