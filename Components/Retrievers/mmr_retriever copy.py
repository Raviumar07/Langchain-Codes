from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

texts = [
    "Refunds are processed within 7 business days.",
    "Refunds may take longer during holidays.",
    "Orders can be cancelled within 24 hours.",
    "Support is available 24/7 via chat and email."
]

docs = [Document(page_content=t, metadata={"source": "policy"}) for t in texts]

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = FAISS.from_documents(docs, embeddings)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

docs = retriever.invoke("How long does refund take?")




