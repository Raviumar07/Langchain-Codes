from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Sample knowledge base
texts = [
    "Refunds are processed within 7 business days.",
    "Orders can be cancelled within 24 hours.",
    "Customer support is available 24/7 via chat.",
    "Refunds may take longer during holidays."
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

# 3. Create similarity search retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2}
)

# 4. Query
docs = retriever.invoke("How long does a refund take?")

# 5. Display results
for i, doc in enumerate(docs, 1):
    print(f"{i}. {doc.page_content}")