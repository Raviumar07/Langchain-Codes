from langchain_community.vectorstores import Pinecone
import pinecone

pinecone.init(api_key="KEY", environment="ENV")

index = pinecone.Index("my-index")

vectorstore = Pinecone(
    index=index,
    embedding=embeddings,
    text_key="text"
)