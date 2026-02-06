# 🤖 Domain-Specific RAG Assistant

A production-ready Retrieval-Augmented Generation (RAG) system that answers questions based **exclusively** on your provided documents.

## ✨ Features

- **Strict source-based answering**: Only uses information from indexed documents
- **Precise citations**: Every answer includes source references
- **Multi-format support**: PDF, DOCX, TXT, and Markdown files
- **Vector-based retrieval**: Fast semantic search using ChromaDB
- **Configurable**: Easy customization for different domains

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up OpenAI API Key

```bash
# Windows (PowerShell)
$env:OPENAI_API_KEY="your-api-key-here"

# Linux/Mac
export OPENAI_API_KEY="your-api-key-here"
```

### 3. Add Your Documents

Place your documents in the `documents/` folder:

```
RAG/
├── documents/
│   ├── company_policies.pdf
│   ├── technical_docs.docx
│   └── guidelines.txt
└── ...
```

### 4. Run the System

```bash
python main.py
```

The system will:
1. Index your documents (first run only)
2. Create vector embeddings
3. Start the Q&A interface

## 📖 Usage

### Interactive Mode

```
❓ Your question: What is the vacation policy?

🔍 Searching documents...

📝 ANSWER:
According to the company policies, employees are entitled to 15 days 
of paid vacation per year... [Source: company_policies.pdf | section 3.2]

📚 SOURCES:
1. company_policies.pdf (Relevance: 94.2%)
```

### Commands

- **`reload`** - Re-index all documents
- **`quit`** or **`exit`** - Exit the system

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Domain Configuration
DOMAIN_NAME = "Company HR Policies"
DOMAIN_DESCRIPTION = "Internal HR policies, procedures, and guidelines"

# Retrieval Settings
TOP_K_RESULTS = 5  # Number of document chunks to retrieve
CHUNK_SIZE = 512   # Size of text chunks

# LLM Settings
LLM_MODEL = "gpt-4o-mini"  # or "gpt-3.5-turbo"
```

## 🔧 Advanced Usage

### Programmatic API

```python
from rag_system import RAGSystem

rag = RAGSystem()
rag.load_documents("./my_docs")

result = rag.answer_question(
    "What are the safety guidelines?",
    api_key="your-api-key"
)

print(result['answer'])
print(result['sources'])
```

### Custom Domain

1. Update `DOMAIN_NAME` in `config.py`
2. Update `DOMAIN_DESCRIPTION` with specific focus
3. Add domain-specific documents to `documents/`

## 📁 Project Structure

```
RAG/
├── main.py              # CLI interface
├── rag_system.py        # Core RAG implementation
├── prompts.py           # System prompt template
├── config.py            # Configuration settings
├── requirements.txt     # Dependencies
├── documents/           # Your documents here
└── vector_store/        # ChromaDB storage (auto-created)
```

## 🎯 System Behavior

The assistant follows **strict rules**:

1. ✅ Answers ONLY from provided documents
2. ✅ Cites sources for all statements
3. ✅ Admits when information is not available
4. ❌ Never uses external knowledge or assumptions
5. ❌ Never speculates or infers beyond the text

If documents don't contain the answer:
> "I don't have enough information in the available documents to answer this question reliably."

## 🔍 Troubleshooting

### No documents indexed
- Check that files are in `documents/` folder
- Verify file formats: `.txt`, `.pdf`, `.docx`, `.md`
- Run with `reload` command

### Low relevance scores
- Increase `TOP_K_RESULTS` in `config.py`
- Decrease `CHUNK_SIZE` for more granular retrieval
- Lower `SIMILARITY_THRESHOLD`

### API errors
- Verify `OPENAI_API_KEY` is set correctly
- Check API quota and billing
- Try switching to `gpt-3.5-turbo` for lower cost

## 📊 Supported Document Formats

| Format | Extension | Status |
|--------|-----------|--------|
| Text | `.txt` | ✅ |
| Markdown | `.md` | ✅ |
| PDF | `.pdf` | ✅ (requires PyPDF2) |
| Word | `.docx` | ✅ (requires python-docx) |

## 🛠️ Customization Examples

### Use Case: Python Documentation Assistant
```python
# config.py
DOMAIN_NAME = "Python 3.12 Documentation"
DOMAIN_DESCRIPTION = "Official Python docs, standard library, and best practices"
# Add Python docs to documents/
```

### Use Case: Company Knowledge Base
```python
# config.py
DOMAIN_NAME = "Acme Corp Knowledge Base"
DOMAIN_DESCRIPTION = "Internal procedures, policies, and technical documentation"
# Add company docs to documents/
```

## 📝 License

MIT License - feel free to use for any purpose!

## 🤝 Contributing

Contributions welcome! This is a template system designed to be extended.
