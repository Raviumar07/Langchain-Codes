# ===============================
# 1. IMPORTS
# ===============================
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ===============================
# 2. LOAD DOCUMENTS
# ===============================
loader = TextLoader("data.txt")
documents = loader.load()


# ===============================
# 3. SPLIT DOCUMENTS
# ===============================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)


# ===============================
# 4. CREATE EMBEDDINGS
# ===============================
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)


# ===============================
# 5. CREATE VECTOR STORE
# ===============================
vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)


# ===============================
# 6. CREATE RETRIEVER (MMR ⭐)
# ===============================
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 15,
        "lambda_mult": 0.5
    }
)


# ===============================
# 7. CREATE PROMPT
# ===============================
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. "
     "Answer ONLY using the provided context. "
     "If the answer is not present, say 'I don't know'."),
    ("human",
     "Context:\n{context}\n\nQuestion:\n{question}")
])


# ===============================
# 8. CREATE LLM
# ===============================
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


# ===============================
# 9. OUTPUT PARSER
# ===============================
parser = StrOutputParser()


# ===============================
# 10. RAG CHAIN
# ===============================
def rag_chain(question: str):
    # Retrieve documents
    docs = retriever.invoke(question)

    # Combine context
    context = "\n\n".join(doc.page_content for doc in docs)

    # Run LLM
    response = (prompt | llm | parser).invoke({
        "context": context,
        "question": question
    })

    return response


# ===============================
# 11. RUN QUERY
# ===============================
query = "How long does a refund take?"
answer = rag_chain(query)

print("Question:", query)
print("Answer:", answer)
