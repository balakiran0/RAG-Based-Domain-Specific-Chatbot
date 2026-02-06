"""
Configuration settings for the RAG system.
"""

# Domain Configuration
DOMAIN_NAME = "General Knowledge"  # Change this to your specific domain
DOMAIN_DESCRIPTION = "General purpose assistant with document-based knowledge"  # Customize this

# Embedding Model Configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Lightweight, fast model
# Alternative: "sentence-transformers/all-mpnet-base-v2" for better quality

# Vector Store Configuration
VECTOR_DB_PATH = "./vector_store"
CHUNK_SIZE = 512  # Characters per chunk
CHUNK_OVERLAP = 50  # Overlap between chunks

# Retrieval Configuration
TOP_K_RESULTS = 5  # Number of top results to retrieve
SIMILARITY_THRESHOLD = 0.5  # Minimum similarity score (0-1)

# LLM Configuration (using OpenAI as example)
LLM_MODEL = "gpt-4o-mini"  # or "gpt-3.5-turbo" for lower cost
LLM_TEMPERATURE = 0.0  # Keep deterministic for factual responses
LLM_MAX_TOKENS = 1000

# Document Processing
SUPPORTED_FORMATS = [".txt", ".pdf", ".docx", ".md"]
DOCUMENTS_PATH = "./documents"  # Place your documents here
