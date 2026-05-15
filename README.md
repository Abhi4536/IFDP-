# Financial Document RAG System

A production-ready RAG (Retrieval-Augmented Generation) pipeline for financial documents. Upload PDFs and ask natural language questions – the system returns the most relevant chunks using vector search.

## Features

- Upload PDF documents via REST API
- Extract text using PyPDF
- Chunk documents intelligently
- Generate embeddings with sentence-transformers (all-MiniLM-L6-v2)
- Store and search vectors using ChromaDB
- Ask questions and get relevant text chunks

## Tech Stack

- FastAPI (backend)
- PyPDF (text extraction)
- Sentence-Transformers (embeddings)
- ChromaDB (vector database)

## Quick Start

### Prerequisites

- Python 3.10+
- Git

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/financial-document-rag.git
cd financial-document-rag
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txtgit add .