1. Step up project

On Linux:
_ python3 -m venv .venv

2. Activate venv:
_ source .venv/bin/activate

3. Initialize Project
_ uv init .

4. 
_ pip install chromadb ollama langchain langchain-ollama streamlit

5. 
_ ollama pull llama3.2:latest

6. fix bug
_ pip install "langchain_ollama==0.1.0"
_ pip install "langchain<0.2.0"

