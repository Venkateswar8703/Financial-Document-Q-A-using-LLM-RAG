import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_DB_DIR = "chroma_db"

class VDBManager:
    def __init__(self):
        self.persist_directory = CHROMA_DB_DIR
        # Using HuggingFace embeddings for high-quality, free, local embedding capability
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vector_store = self._init_db()

    def _init_db(self):
        if not os.path.exists(self.persist_directory):
            os.makedirs(self.persist_directory)
            
        return Chroma(
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory
        )

    def add_documents(self, chunks):
        # We can add documents directly
        self.vector_store.add_documents(chunks)
    
    def get_retriever(self, k=5):
        # Base semantic search retriever
        return self.vector_store.as_retriever(search_kwargs={"k": k})
        
    def similarity_search_with_score(self, query, k=5):
         return self.vector_store.similarity_search_with_score(query, k=k)

if __name__ == "__main__":
    # Quick test connection
    vdb = VDBManager()
    print("[INFO] VectorStore engine initialized via FAISS/ChromaDB.")
