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

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

compressor = LLMChainExtractor.from_llm(
    ChatOpenAI(model="gpt-4o-mini")
)

base_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

retriever = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor
)

docs = retriever.invoke("refund timeline")

