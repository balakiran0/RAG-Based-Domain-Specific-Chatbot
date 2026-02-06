"""
Core RAG (Retrieval-Augmented Generation) system implementation.
"""

import os
from typing import List, Tuple
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import openai

from config import (
    EMBEDDING_MODEL, VECTOR_DB_PATH, CHUNK_SIZE, CHUNK_OVERLAP,
    TOP_K_RESULTS, SIMILARITY_THRESHOLD, LLM_MODEL, LLM_TEMPERATURE,
    LLM_MAX_TOKENS, DOCUMENTS_PATH, SUPPORTED_FORMATS,
    DOMAIN_NAME, DOMAIN_DESCRIPTION
)
from prompts import format_prompt


class RAGSystem:
    """RAG system for domain-specific question answering."""
    
    def __init__(self):
        """Initialize the RAG system."""
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
        try:
            self.collection = self.chroma_client.get_collection("documents")
            print(f"✓ Loaded existing collection with {self.collection.count()} documents")
        except:
            self.collection = self.chroma_client.create_collection(
                name="documents",
                metadata={"hnsw:space": "cosine"}
            )
            print("✓ Created new document collection")
    
    def chunk_text(self, text: str, chunk_size: int = CHUNK_SIZE, 
                   overlap: int = CHUNK_OVERLAP) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Input text to chunk
            chunk_size: Size of each chunk in characters
            overlap: Overlap between consecutive chunks
            
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end]
            
            # Try to break at sentence boundaries
            if end < text_length:
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > chunk_size * 0.5:  # Only break if not too early
                    end = start + break_point + 1
                    chunk = text[start:end]
            
            chunks.append(chunk.strip())
            start = end - overlap
        
        return [c for c in chunks if c]  # Filter empty chunks
    
    def load_documents(self, directory: str = DOCUMENTS_PATH):
        """
        Load and index documents from a directory.
        
        Args:
            directory: Path to documents directory
        """
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✓ Created documents directory: {directory}")
            print(f"  Please add your documents to this folder.")
            return
        
        doc_files = []
        for ext in SUPPORTED_FORMATS:
            doc_files.extend(Path(directory).rglob(f"*{ext}"))
        
        if not doc_files:
            print(f"⚠ No documents found in {directory}")
            print(f"  Supported formats: {', '.join(SUPPORTED_FORMATS)}")
            return
        
        print(f"📄 Processing {len(doc_files)} documents...")
        
        all_chunks = []
        all_metadatas = []
        all_ids = []
        
        for i, doc_path in enumerate(doc_files):
            try:
                # Read document
                if doc_path.suffix == '.txt' or doc_path.suffix == '.md':
                    with open(doc_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                elif doc_path.suffix == '.pdf':
                    # You'll need to install PyPDF2: pip install PyPDF2
                    import PyPDF2
                    with open(doc_path, 'rb') as f:
                        reader = PyPDF2.PdfReader(f)
                        text = " ".join([page.extract_text() for page in reader.pages])
                elif doc_path.suffix == '.docx':
                    # You'll need to install python-docx: pip install python-docx
                    import docx
                    doc = docx.Document(doc_path)
                    text = " ".join([para.text for para in doc.paragraphs])
                else:
                    continue
                
                # Chunk the document
                chunks = self.chunk_text(text)
                
                # Create metadata for each chunk
                for j, chunk in enumerate(chunks):
                    all_chunks.append(chunk)
                    all_metadatas.append({
                        "source": doc_path.name,
                        "chunk_id": j,
                        "total_chunks": len(chunks)
                    })
                    all_ids.append(f"{doc_path.stem}_{j}")
                
                print(f"  ✓ {doc_path.name}: {len(chunks)} chunks")
                
            except Exception as e:
                print(f"  ✗ Error processing {doc_path.name}: {str(e)}")
        
        if all_chunks:
            # Generate embeddings
            print(f"🔄 Generating embeddings for {len(all_chunks)} chunks...")
            embeddings = self.embedding_model.encode(all_chunks).tolist()
            
            # Store in vector database
            self.collection.add(
                embeddings=embeddings,
                documents=all_chunks,
                metadatas=all_metadatas,
                ids=all_ids
            )
            print(f"✓ Indexed {len(all_chunks)} chunks into vector store")
    
    def retrieve_context(self, query: str, top_k: int = TOP_K_RESULTS) -> Tuple[str, List[dict]]:
        """
        Retrieve relevant context for a query.
        
        Args:
            query: User's question
            top_k: Number of top results to retrieve
            
        Returns:
            Tuple of (formatted context string, list of source metadata)
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])[0].tolist()
        
        # Search vector database
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        if not results['documents'] or not results['documents'][0]:
            return "No relevant context found.", []
        
        # Format context with sources
        context_parts = []
        sources = []
        
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        )):
            similarity = 1 - distance  # Convert distance to similarity
            
            if similarity >= SIMILARITY_THRESHOLD:
                context_parts.append(
                    f"[Context {i+1}] (Source: {metadata['source']})\n{doc}\n"
                )
                sources.append({
                    "source": metadata['source'],
                    "similarity": similarity,
                    "chunk_id": metadata['chunk_id']
                })
        
        if not context_parts:
            return "No relevant context found above the similarity threshold.", []
        
        return "\n".join(context_parts), sources
    
    def answer_question(self, question: str, api_key: str = None) -> dict:
        """
        Answer a question using RAG.
        
        Args:
            question: User's question
            api_key: OpenAI API key (optional, can use env var OPENAI_API_KEY)
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        # Retrieve context
        context, sources = self.retrieve_context(question)
        
        # Format prompt
        prompt = format_prompt(
            domain_name=DOMAIN_NAME,
            domain_description=DOMAIN_DESCRIPTION,
            retrieved_context=context,
            question=question
        )
        
        # Set API key
        if api_key:
            openai.api_key = api_key
        elif not openai.api_key:
            openai.api_key = os.getenv("OPENAI_API_KEY")
        
        if not openai.api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        # Generate answer
        try:
            response = openai.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS
            )
            
            answer = response.choices[0].message.content
            
            return {
                "answer": answer,
                "sources": sources,
                "context_used": context,
                "model": LLM_MODEL,
                "success": True
            }
            
        except Exception as e:
            return {
                "answer": f"Error generating answer: {str(e)}",
                "sources": sources,
                "context_used": context,
                "success": False,
                "error": str(e)
            }
