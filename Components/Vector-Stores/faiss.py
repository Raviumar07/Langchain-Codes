from langchain_community.vectorstores import FAISS

vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

docs = vectorstore.similarity_search("refund policy", k=3)