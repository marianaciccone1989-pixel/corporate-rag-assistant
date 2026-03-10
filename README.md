# AI Corporate Brain

AI Corporate Brain is a local **Retrieval-Augmented Generation (RAG)** system designed to answer questions about PDF documents using a local LLM.

The system runs entirely locally using Ollama and a lightweight language model, making it suitable for machines with limited hardware resources.

It combines document ingestion, semantic embeddings, vector search using FAISS, and a local LLM to generate context-aware answers.

---

# Demo

![Demo](assets/demo.gif)

---

# Interface

![Streamlit Chat](assets/streamlit_chat.png)

---

# Architecture

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline.

System flow:

User Question  
↓  
Vector Retrieval (FAISS)  
↓  
Candidate Document Chunks  
↓  
Reranking (CrossEncoder)  
↓  
Context Selection  
↓  
LLM Generation (Ollama)  
↓  
Final Answer with Sources  

Pipeline steps:

1. PDF documents are uploaded through the Streamlit interface
2. Documents are loaded and split into chunks
3. Sentence embeddings are generated
4. Vectors are stored in a FAISS vector database
5. FAISS retrieves the most semantically similar chunks
6. A CrossEncoder reranker reorders the results
7. The best chunks are sent to the LLM as context
8. The LLM generates the final answer
9. The system returns the answer along with document sources

---

# Tech Stack

- Python
- LangChain
- FAISS (Vector Database)
- Sentence Transformers
- Ollama (Local LLM runtime)
- Streamlit
- CrossEncoder Reranking

---

# Project Structure


ai-corporate-brain

data/ # PDF documents
faiss_index/ # Vector database

src/
brain_engine.py
data_loader.py
vector_store_manager.py

tests/
test_loader.py
test_vector.py
test_brain.py

assets/
demo.gif
streamlit_chat.png

app.py
requirements.txt
README.md


---

# Installation

### 1 Install Ollama

https://ollama.com

### 2 Download the model


ollama pull llama3.2:1b


### 3 Clone the repository


git clone https://github.com/yourusername/ai-corporate-brain.git

cd ai-corporate-brain


### 4 Create virtual environment


python -m venv venv


Activate environment:

Linux / Mac


source venv/bin/activate


Windows


venv\Scripts\activate


### 5 Install dependencies


pip install -r requirements.txt


---

# Running the Application

Start the Streamlit interface:


streamlit run app.py


---

# How It Works

1. The user uploads a PDF document through the interface
2. The document is processed and split into text chunks
3. Each chunk is converted into embeddings
4. Embeddings are stored in the FAISS vector database
5. When a question is asked:

   - FAISS retrieves the most relevant chunks
   - A reranker reorders them by relevance
   - The best chunks are inserted into the prompt
   - The LLM generates the final answer

6. The system returns the answer along with the document source.

---

# Key Features

- Local RAG pipeline
- PDF document ingestion
- Multi-document semantic search
- FAISS vector database
- CrossEncoder reranking
- Source citation for answers
- Streamlit chat interface
- Runs fully offline

---

# Why This Project

This project demonstrates a **production-style Retrieval-Augmented Generation architecture** running locally with minimal hardware requirements.

It showcases how modern AI systems combine:

- vector search
- retrieval pipelines
- local language models
- document processing
- interactive interfaces

to build practical AI applications.

---

# Author

Mariana Ciccone