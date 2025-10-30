from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

PERSIST_DIR = "./chroma_db"

def create_or_load_collection(documents=[]):
    """
    Creates a local Chroma collection or loads it if already exists.
    Optionally adds documents.
    """
    # Initialize embeddings
    embedder = OllamaEmbeddings(model="nomic-embed-text")
    
    # Load or create vector store
    db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embedder)

    # Add documents if any
    if documents:
        ids = [f"doc_{i}" for i in range(len(documents))]
        db.add_texts(texts=documents, ids=ids)
        db.persist()
        print(f"Added {len(documents)} documents to the collection.")
    else:
        print("No new documents to add. Loaded existing collection.")
    
    return db

if __name__ == "__main__":
    chunks = [
        "Psu is a Prince of Songkla University in Thailand.",
        "MCS is a Bachelor of Mathematics and Computer Science Faculty of Science and Technology Prince of Songkla University, Pattani Campus.",
        "In MCS lab room is using MSI and Asus desktop computer."
    ]
    create_or_load_collection(chunks)
