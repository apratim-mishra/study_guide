
import os
import json
import logging
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from dotenv import load_dotenv


load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



class EmbedStore:
    def __init__(self, embedding_model: str = "text-embedding-3-small", 
                 chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize the embedding store with OpenAI embeddings and FAISS"""
        self.embeddings = OpenAIEmbeddings(
            model=embedding_model,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        self.vector_store = None
        self.store_dir = Path("data/vector_stores")
        self.store_dir.mkdir(parents=True, exist_ok=True)
        
    def process_content(self, content: str, metadata: Dict = None) -> List[Document]:
        """Split content into chunks and create documents"""
        if not content:
            return []
        
        # Split text into chunks
        chunks = self.text_splitter.split_text(content)
        
        # Create documents with metadata
        documents = []
        for i, chunk in enumerate(chunks):
            doc_metadata = metadata.copy() if metadata else {}
            doc_metadata["chunk_index"] = i
            doc_metadata["chunk_total"] = len(chunks)
            
            documents.append(Document(
                page_content=chunk,
                metadata=doc_metadata
            ))
        
        logger.info(f"Created {len(documents)} document chunks")
        return documents
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the vector store"""
        if not documents:
            logger.warning("No documents to add")
            return
        
        if self.vector_store is None:
            # Create new vector store
            self.vector_store = FAISS.from_documents(
                documents, 
                self.embeddings
            )
            logger.info(f"Created new vector store with {len(documents)} documents")
        else:
            # Add to existing store
            self.vector_store.add_documents(documents)
            logger.info(f"Added {len(documents)} documents to existing store")
    
    def build_from_sources(self, transcript_path: str = None, pdf_path: str = None) -> None:
        """Build vector store from transcript and PDF files"""
        all_documents = []
        
        # Process transcript
        if transcript_path and Path(transcript_path).exists():
            with open(transcript_path, 'r') as f:
                if transcript_path.endswith('.json'):
                    data = json.load(f)
                    content = data.get('text', '')
                else:
                    content = f.read()
                
                docs = self.process_content(
                    content,
                    metadata={"source": "transcript", "file": transcript_path}
                )
                all_documents.extend(docs)
                logger.info(f"Processed transcript: {len(docs)} chunks")
        
        # Process PDF text
        if pdf_path and Path(pdf_path).exists():
            with open(pdf_path, 'r') as f:
                if pdf_path.endswith('.json'):
                    data = json.load(f)
                    content = data.get('text', '')
                else:
                    content = f.read()
                
                docs = self.process_content(
                    content,
                    metadata={"source": "pdf", "file": pdf_path}
                )
                all_documents.extend(docs)
                logger.info(f"Processed PDF: {len(docs)} chunks")
        
        # Add all documents to store
        if all_documents:
            self.add_documents(all_documents)
            logger.info(f"Total documents in store: {len(all_documents)}")
        else:
            logger.warning("No documents to process")
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Search for similar documents"""
        if self.vector_store is None:
            logger.error("Vector store not initialized")
            return []
        
        results = self.vector_store.similarity_search(query, k=k)
        logger.info(f"Found {len(results)} similar documents for query")
        return results
    
    def similarity_search_with_score(self, query: str, k: int = 4) -> List[Tuple[Document, float]]:
        """Search with similarity scores"""
        if self.vector_store is None:
            logger.error("Vector store not initialized")
            return []
        
        results = self.vector_store.similarity_search_with_score(query, k=k)
        logger.info(f"Found {len(results)} documents with scores")
        return results
    
    def save_store(self, name: str = "default") -> str:
        """Save vector store to disk"""
        if self.vector_store is None:
            logger.error("No vector store to save")
            return ""
        
        store_path = self.store_dir / name
        self.vector_store.save_local(str(store_path))
        
        # Save metadata
        metadata_path = store_path / "metadata.json"
        metadata = {
            "name": name,
            "chunk_size": self.text_splitter._chunk_size,
            "chunk_overlap": self.text_splitter._chunk_overlap
        }
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Vector store saved to {store_path}")
        return str(store_path)
    
    def load_store(self, name: str = "default") -> bool:
        """Load vector store from disk"""
        store_path = self.store_dir / name
        
        if not store_path.exists():
            logger.error(f"Store not found: {store_path}")
            return False
        
        try:
            self.vector_store = FAISS.load_local(
                str(store_path), 
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info(f"Vector store loaded from {store_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load store: {e}")
            return False
    
    def clear_store(self) -> None:
        """Clear the current vector store"""
        self.vector_store = None
        logger.info("Vector store cleared")
    
    def get_store_info(self) -> Dict:
        """Get information about the current vector store"""
        if self.vector_store is None:
            return {"status": "not_initialized"}
        
        # FAISS doesn't have a direct doc count method, so we estimate
        return {
            "status": "initialized",
            "embedding_model": getattr(self.embeddings, "model", "text-embedding-3-small"),
            "chunk_size": self.text_splitter._chunk_size,
            "chunk_overlap": self.text_splitter._chunk_overlap
        }

if __name__ == "__main__":
    # Test the embed store
    store = EmbedStore()
    
    # Test with sample content
    sample_transcript = "This is a sample transcript about machine learning and neural networks."
    sample_pdf = "Chapter 1 discusses the fundamentals of deep learning architectures."
    
    # Process content
    docs1 = store.process_content(sample_transcript, {"source": "transcript"})
    docs2 = store.process_content(sample_pdf, {"source": "pdf"})
    
    # Add to store
    store.add_documents(docs1 + docs2)
    
    # Test search
    results = store.similarity_search("What is machine learning?", k=2)
    for doc in results:
        print(f"Content: {doc.page_content[:100]}...")
        print(f"Source: {doc.metadata.get('source')}\n")
    
    # Save store
    save_path = store.save_store("test_store")
    print(f"Store saved to: {save_path}")