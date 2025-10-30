from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from chroma_db import create_or_load_collection

def rag_pipeline():
    """
    Initializes the RAG pipeline using the local Chroma collection.
    """
    # Load existing Chroma collection
    db = create_or_load_collection()  # no empty list

    retriever = db.as_retriever(search_kwargs={"k": 5})

    # Initialize LLM
    llm = OllamaLLM(model="llama3.2:latest")

    # Build RAG chain
    chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)

    # Reference answer
    # chain = RetrievalQA.from_chain_type(
    #     llm=llm,
    #     chain_type="stuff",
    #     retriever=retriever,
    #     return_source_documents=True
    # )

    return chain
