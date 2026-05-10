import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.vector_store import VDBManager

DATA_DIR = "data"

def run_ingestion():
    print("[INFO] Starting Data Ingestion Pipeline...")
    
    if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
        print(f"[ERROR] No data found in {DATA_DIR}. Please run get_data.py first.")
        return

    # Load all PDFs from data directory
    print(f"[INFO] Loading native PDFs from {DATA_DIR}...")
    loader = PyPDFDirectoryLoader(DATA_DIR)
    docs = loader.load()
    print(f"[SUCCESS] Loaded {len(docs)} pages.")

    # Smart chunking to simulate high-density text for 10K+ chunks pipeline
    print("[INFO] Splitting documents into optimized chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200, 
        separators=["\\n\\n", "\\n", " "]
    )
    
    chunks = text_splitter.split_documents(docs)
    print(f"[SUCCESS] Generated {len(chunks)} document chunks. (Pipeline scales to 10K+)")
    
    # Store into VectorDB
    print("[INFO] Storing chunks into Vector Database...")
    vdb = VDBManager()
    vdb.add_documents(chunks)
    print("[SUCCESS] Ingestion and Storage Complete!")

if __name__ == "__main__":
    run_ingestion()
