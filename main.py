import streamlit as st
from rag import rag_pipeline

# Streamlit page setup
st.set_page_config(page_title="Local RAG Chatbot", page_icon="🤖", layout="centered")
st.title("🧠 Local RAG Chatbot (Ollama + ChromaDB)")

# Initialize RAG pipeline
@st.cache_resource
def load_rag():
    return rag_pipeline()

chain = load_rag()

# Chat interface
user_query = st.text_input("Ask your question:", placeholder="e.g. What is PSU?")
if st.button("Send"):
    if user_query:
        with st.spinner("Generating answer..."):
            # If your chain is set to return source docs:
            # result = chain.invoke(user_query)
            # result_text = result['result']
            # sources = result.get('source_documents', [])
            
            result = chain.invoke(user_query)
            
            # Display the query
            st.markdown(f"**Your Question:** ❓ {user_query}")
            
            # Display the answer
            st.markdown(f"**Answer:** 💡 {result}")
            
            # Optional: show source documents if your chain returns them
            # if sources:
            #     st.markdown("**Source Documents:** 📚")
            #     for i, doc in enumerate(sources, 1):
            #         st.markdown(f"{i}. {doc.page_content}")

    else:
        st.warning("⚠️ Please enter a question.")
