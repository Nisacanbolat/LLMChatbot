import os
from langchain.document_loaders import PyPDFLoader, JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

def load_documents():
    # PDF yükle
    pdf_loader = PyPDFLoader("./data/ic_holding_docs.pdf")
    pdf_pages = pdf_loader.load()
    
    # JSON (Hugging Face FAQ) yükle
    json_loader = JSONLoader(
        file_path="./data/ic_faq.json",
        jq_schema=".questions[]",
        text_content=False
    )
    faq_data = json_loader.load()
    
    return pdf_pages + faq_data

def create_vector_db():
    documents = load_documents()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    
    # Hugging Face embedding modeli
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )
    
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local("ic_holding_index")
    print("✅ Vektör veritabanı oluşturuldu!")

if __name__ == "__main__":
    create_vector_db()