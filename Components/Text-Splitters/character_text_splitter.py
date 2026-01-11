from langchain.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader

loader=TextLoader("company_notes.txt")
doc=loader.load()

splitter=CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks=splitter.split_text(doc)