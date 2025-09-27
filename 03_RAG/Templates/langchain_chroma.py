"""RAG com LangChain + Chroma (ilustrativo)
pip install langchain langchain-community chromadb openai python-dotenv
"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

persist_dir = os.path.join(os.path.dirname(__file__), "chroma_db")

texts = open(os.path.join(os.path.dirname(__file__), "..", "data", "sample.txt"), "r", encoding="utf-8").read()
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
docs = [Document(page_content=c) for c in splitter.split_text(texts)]

emb = OpenAIEmbeddings()
vectordb = Chroma.from_documents(documents=docs, embedding=emb, persist_directory=persist_dir)
vectordb.persist()

query = "Qual a ideia central de RAG?"
for d in vectordb.similarity_search(query, k=2):
    print("-", d.page_content[:120], "...")
