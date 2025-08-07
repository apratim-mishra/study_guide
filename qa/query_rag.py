import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from langchain_core.prompts import PromptTemplate
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from qa.embed_store import EmbedStore


load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryRAG:
    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.1):
        """Initialize the RAG query system"""
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        self.embed_store = EmbedStore()
        
        # Custom prompt for Q&A
        self.qa_prompt = PromptTemplate(
            template="""You are a helpful AI tutor assistant. Use the following pieces of context to answer the question at the end. 
If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.
Always cite which source (transcript or PDF) your answer comes from when possible.

Context:
{context}

Question: {input}

Helpful Answer:""",
            input_variables=["context", "input"]
        )
        
        self.qa_chain = None
        
    def initialize_qa_chain(self) -> bool:
        """Initialize the QA chain with the vector store"""
        if self.embed_store.vector_store is None:
            logger.error("Vector store not initialized")
            return False
        
        try:
            # Create QA chain

            document_chain = create_stuff_documents_chain(self.llm, self.qa_prompt)
            
            # Create QA chain
            self.qa_chain = create_retrieval_chain(
                self.embed_store.vector_store.as_retriever(search_kwargs={"k": 4}),
                document_chain
            )
            logger.info("QA chain initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize QA chain: {e}")
            return False
    
    def query(self, question: str) -> Dict:
        """Query the RAG system"""
        if self.qa_chain is None:
            if not self.initialize_qa_chain():
                return {
                    "answer": "System not initialized. Please load or build the knowledge base first.",
                    "sources": []
                }
        
        try:
            # Run query
            result = self.qa_chain.invoke({"input": question})
            
            # Extract source information
            sources = []
            for doc in result.get("context", []):
                sources.append({
                    "content": doc.page_content[:200] + "...",  # Preview
                    "metadata": doc.metadata
                })
            
            return {
                "question": question,
                "answer": result["answer"],
                "sources": sources
            }
            
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return {
                "question": question,
                "answer": f"Error processing query: {str(e)}",
                "sources": []
            }
    
    def batch_query(self, questions: List[str]) -> List[Dict]:
        """Process multiple questions"""
        results = []
        for question in questions:
            logger.info(f"Processing question: {question[:50]}...")
            result = self.query(question)
            results.append(result)
        return results
    
    def query_with_context(self, question: str, additional_context: str = "") -> Dict:
        """Query with additional context"""
        if additional_context:
            augmented_question = f"{additional_context}\n\nQuestion: {question}"
        else:
            augmented_question = question
        
        return self.query(augmented_question)
    
    def get_relevant_chunks(self, query: str, k: int = 4) -> List[Dict]:
        """Get relevant chunks without generating an answer"""
        if self.embed_store.vector_store is None:
            return []
        
        docs = self.embed_store.similarity_search_with_score(query, k=k)
        
        chunks = []
        for doc, score in docs:
            chunks.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "similarity_score": float(score)
            })
        
        return chunks
    
    def load_knowledge_base(self, store_name: str = "default") -> bool:
        """Load an existing knowledge base"""
        success = self.embed_store.load_store(store_name)
        if success:
            logger.info(f"Knowledge base '{store_name}' loaded")
            self.qa_chain = None  # Reset chain to reinitialize with new store
        return success
    
    def build_knowledge_base(self, transcript_path: str = None, pdf_path: str = None,
                           store_name: str = "default") -> bool:
        """Build a new knowledge base from sources"""
        try:
            # Clear existing store
            self.embed_store.clear_store()
            
            # Build from sources
            self.embed_store.build_from_sources(transcript_path, pdf_path)
            
            # Save the store
            self.embed_store.save_store(store_name)
            
            # Reset QA chain
            self.qa_chain = None
            
            logger.info(f"Knowledge base '{store_name}' built and saved")
            return True
            
        except Exception as e:
            logger.error(f"Failed to build knowledge base: {e}")
            return False
    
    def answer_from_sources(self, question: str, transcript_text: str = "", 
                           pdf_text: str = "") -> Dict:
        """Answer a question directly from provided sources (no persistence)"""
        # Create temporary store
        temp_store = EmbedStore()
        
        # Process sources
        docs = []
        if transcript_text:
            docs.extend(temp_store.process_content(
                transcript_text, 
                {"source": "transcript"}
            ))
        if pdf_text:
            docs.extend(temp_store.process_content(
                pdf_text,
                {"source": "pdf"}
            ))
        
        if not docs:
            return {
                "question": question,
                "answer": "No content provided to answer from.",
                "sources": []
            }
        
        # Add documents
        temp_store.add_documents(docs)
        
        # Create temporary QA chain
        document_chain = create_stuff_documents_chain(self.llm, self.qa_prompt)
        temp_chain = create_retrieval_chain(
            temp_store.vector_store.as_retriever(search_kwargs={"k": 3}),
            document_chain
        )
        
        # Run query
        result = temp_chain.invoke({"input": question})
        
        # Format response
        sources = []
        for doc in result.get("context", []):
            sources.append({
                "content": doc.page_content[:200] + "...",
                "metadata": doc.metadata
            })
        
        return {
            "question": question,
            "answer": result["answer"],
            "sources": sources
        }
    
    def save_qa_session(self, qa_history: List[Dict], filename: str = "qa_session") -> str:
        """Save Q&A session history"""
        output_dir = Path("data/qa_sessions")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / f"{filename}.json"
        with open(output_path, 'w') as f:
            json.dump(qa_history, f, indent=2)
        
        logger.info(f"Q&A session saved to {output_path}")
        return str(output_path)

if __name__ == "__main__":
    # Test the RAG system
    rag = QueryRAG()
    
    # Test with sample content
    sample_transcript = """
    Machine learning is a type of artificial intelligence that allows computers to learn 
    without being explicitly programmed. There are three main types: supervised learning, 
    unsupervised learning, and reinforcement learning.
    """
    
    sample_pdf = """
    Deep learning is a subset of machine learning that uses neural networks with multiple 
    layers. Common architectures include CNNs for image processing and RNNs for sequential data.
    """
    
    # Answer from sources
    result = rag.answer_from_sources(
        "What are the types of machine learning?",
        transcript_text=sample_transcript,
        pdf_text=sample_pdf
    )
    
    print(f"Question: {result['question']}")
    print(f"Answer: {result['answer']}")
    print(f"Sources used: {len(result['sources'])}")
    
    # Test batch questions
    questions = [
        "What is machine learning?",
        "What is deep learning?",
        "What are neural networks used for?"
    ]
    
    print("\n--- Batch Query Test ---")
    results = []
    for q in questions:
        r = rag.answer_from_sources(q, sample_transcript, sample_pdf)
        results.append(r)
        print(f"Q: {q}")
        print(f"A: {r['answer'][:100]}...\n")