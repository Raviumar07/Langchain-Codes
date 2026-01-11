from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

docs=[
    "Paris is the capital of France.",
    "Berlin is the capital of Germany.",
    "Madrid is the capital of Spain."
]

embeddings = OpenAIEmbeddings(
    model="text-embedding-ada-002"
)

document_vectors = embeddings.embed_documents(docs)
print(str(document_vectors))
