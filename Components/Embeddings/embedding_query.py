from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(
    model="text-embedding-ada-002"
)

query="What is the capital of France?"

vector=embeddings.embed_query(query)
print(str(vector))
