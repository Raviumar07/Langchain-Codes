from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Sample texts
texts = [
    "Refunds are processed within 7 days.",
    "Orders can be cancelled within 24 hours.",
    "Support is available 24/7."
]

# 1. Create embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# 2. Create vector store
vectorstore = FAISS.from_texts(
    texts=texts,
    embedding=embeddings
)

# 3. Create default retriever
retriever = vectorstore.as_retriever()

# 4. Query retriever
docs = retriever.invoke("How long does refund take?")

# 5. Print results
for doc in docs:
    print(doc.page_content)
