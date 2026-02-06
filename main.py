"""
Main entry point for the RAG system.
"""

import os
import sys
from rag_system import RAGSystem


def main():
    """Main function to run the RAG system."""
    print("=" * 60)
    print("🤖 Domain-Specific RAG Assistant")
    print("=" * 60)
    
    # Initialize RAG system
    rag = RAGSystem()
    
    # Check if documents need to be loaded
    if rag.collection.count() == 0:
        print("\n📚 No documents indexed yet.")
        response = input("Would you like to load documents now? (y/n): ").strip().lower()
        
        if response == 'y':
            rag.load_documents()
            
            if rag.collection.count() == 0:
                print("\n⚠ No documents were indexed. Exiting...")
                return
        else:
            print("Cannot answer questions without indexed documents. Exiting...")
            return
    
    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\n⚠ OPENAI_API_KEY not found in environment variables.")
        api_key = input("Please enter your OpenAI API key (or press Enter to exit): ").strip()
        if not api_key:
            print("Cannot proceed without API key. Exiting...")
            return
    
    print("\n" + "=" * 60)
    print("✓ System ready! Ask questions about your documents.")
    print("  Type 'reload' to re-index documents")
    print("  Type 'quit' or 'exit' to exit")
    print("=" * 60 + "\n")
    
    # Main Q&A loop
    while True:
        try:
            question = input("\n❓ Your question: ").strip()
            
            if not question:
                continue
            
            if question.lower() in ['quit', 'exit']:
                print("\n👋 Goodbye!")
                break
            
            if question.lower() == 'reload':
                print("\n🔄 Reloading documents...")
                # Clear existing collection
                rag.chroma_client.delete_collection("documents")
                rag.collection = rag.chroma_client.create_collection(
                    name="documents",
                    metadata={"hnsw:space": "cosine"}
                )
                rag.load_documents()
                continue
            
            # Get answer
            print("\n🔍 Searching documents...")
            result = rag.answer_question(question, api_key)
            
            if result['success']:
                print("\n" + "=" * 60)
                print("📝 ANSWER:")
                print("=" * 60)
                print(result['answer'])
                
                if result['sources']:
                    print("\n" + "-" * 60)
                    print("📚 SOURCES:")
                    print("-" * 60)
                    for i, source in enumerate(result['sources'], 1):
                        print(f"{i}. {source['source']} (Relevance: {source['similarity']:.2%})")
                else:
                    print("\n⚠ No sources found above similarity threshold.")
                
                print("=" * 60)
            else:
                print(f"\n❌ Error: {result.get('error', 'Unknown error')}")
        
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")


if __name__ == "__main__":
    main()
