from langchain_community.document_loaders import TextLoader
from dotenv import load_dotenv

loader=TextLoader("company_notes.txt")
doc=loader.load()