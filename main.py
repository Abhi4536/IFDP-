import os
import shutil
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, Form
from pypdf import PdfReader
from rag_engine import RAGEngine

app = FastAPI(title="Kiya.ai IFDP System", description="Intelligent Financial Document Processing")

os.makedirs("data", exist_ok=True)
os.makedirs("parsed_output", exist_ok=True)

rag_engines = {}


@app.get("/")
def root():
    return {"message": "Kiya.ai IFDP System - Upload a PDF, then ask questions."}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_filename = f"{timestamp}_{file.filename}"
    file_path = os.path.join("data", safe_filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        reader = PdfReader(file_path)
        extracted_text = ""
        for page in reader.pages:
            extracted_text += page.extract_text()

        if not extracted_text.strip():
            return {"error": "No text could be extracted. Ensure the PDF contains selectable text."}

        parsed_file_path = os.path.join("parsed_output", f"{safe_filename}.txt")
        with open(parsed_file_path, "w", encoding="utf-8") as f:
            f.write(extracted_text)

        rag = RAGEngine()
        chunks = rag.create_chunks(extracted_text)
        num_chunks = await rag.index_document(chunks, safe_filename)
        rag_engines[safe_filename] = rag

        preview = extracted_text[:500] + "..." if len(extracted_text) > 500 else extracted_text
        return {
            "message": "File uploaded and indexed with real embeddings",
            "filename": safe_filename,
            "extracted_text_preview": preview,
            "total_characters": len(extracted_text),
            "num_chunks": num_chunks
        }
    except Exception as e:
        return {"error": str(e), "filename": safe_filename}


@app.post("/ask")
async def ask_question(filename: str = Form(...), question: str = Form(...)):
    if filename not in rag_engines:
        return {"error": f"Document '{filename}' not found. Upload it first."}

    rag = rag_engines[filename]
    relevant_chunks = await rag.search(question, filename, top_k=2)

    if relevant_chunks:
        return {
            "question": question,
            "answer": relevant_chunks[0],
            "retrieved_chunks_count": len(relevant_chunks)
        }
    else:
        return {"question": question, "answer": "No relevant information found."}