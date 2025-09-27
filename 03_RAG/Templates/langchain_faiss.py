"""RAG com LangChain + FAISS (ilustrativo)
pip install langchain langchain-community faiss-cpu openai python-dotenv
"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

# Carrega docs simples
texts = open(os.path.join(os.path.dirname(__file__), "..", "data", "sample.txt"), "r", encoding="utf-8").read()
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
docs = [Document(page_content=c) for c in splitter.split_text(texts)]

# Indexação
emb = OpenAIEmbeddings()  # requer OPENAI_API_KEY
store = FAISS.from_documents(docs, emb)

# Consulta
query = "Como o RAG ajuda desenvolvedores?"
retrieved = store.similarity_search(query, k=2)
print("Contexto recuperado:")
for d in retrieved:
    print("-", d.page_content[:120], "...")
