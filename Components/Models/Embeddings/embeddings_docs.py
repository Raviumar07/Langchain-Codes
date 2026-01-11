from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings=OpenAIEmbeddings(
    model="text-embedding-3-small",
    chunk_size=200,
    chunk_overlap=20
)

docs=["What is machine learning?", "Explain the significance of the Turing test.", "How do neural networks work?"]

vector=embeddings.embed_documents(docs)

print(str(vector))