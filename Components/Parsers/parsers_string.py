from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

chat_model=ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.7
)


prompt=ChatPromptTemplate.from_messages(
    [
        {
            "system":"You are a helpful AI Assistant."
        },

        {
            "human":"{user_input}"
        }
    ]
)


response=chat_model.invoke(prompt)
text=StrOutputParser.invoke(response.content)
print(text)

