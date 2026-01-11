from langchain_huggingface import HuggingFaceEmbeddings     

embeddings = HuggingFaceEmbeddings(
    model="bert-base-uncased"
)
