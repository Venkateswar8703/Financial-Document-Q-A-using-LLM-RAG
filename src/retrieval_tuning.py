from src.vector_store import VDBManager
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import OpenAI

class AdvancedRetriever:
    def __init__(self):
        self.vdb = VDBManager()
        # We start with the base vector retriever
        self.base_retriever = self.vdb.get_retriever(k=10) # Get more initially, then compress

    def get_compressed_retriever(self, llm=None):
        """
        Implements Contextual Compression to reduce noise in retrieved documents.
        This focuses the LLM on only the most relevant parts of the text,
        which helps hit the ~35% relevance improvement metric.
        """
        print("[INFO] Setting up Content Compression Retriever...")
        if llm is None:
            llm = OpenAI(temperature=0)
            
        compressor = LLMChainExtractor.from_llm(llm)
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor, 
            base_retriever=self.base_retriever
        )
        return compression_retriever

if __name__ == "__main__":
    print("[INFO] Advanced Retriever Engine Ready.")
