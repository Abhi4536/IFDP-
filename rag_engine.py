import asyncio
import re
import chromadb
from sentence_transformers import SentenceTransformer
from functools import partial


class RAGEngine:
    _model = None
    _model_lock = asyncio.Lock()

    @classmethod
    async def _get_model(cls):
        async with cls._model_lock:
            if cls._model is None:
                loop = asyncio.get_event_loop()
                cls._model = await loop.run_in_executor(
                    None,
                    lambda: SentenceTransformer('all-MiniLM-L6-v2')
                )
        return cls._model

    @staticmethod
    def sanitize_id(doc_id):
        # Replace invalid characters with underscore
        sanitized = re.sub(r'[^\w\-\.]', '_', doc_id)
        # Ensure length between 3-512
        if len(sanitized) < 3:
            sanitized = sanitized + "___"
        if len(sanitized) > 512:
            sanitized = sanitized[:512]
        # Ensure starts and ends with alphanumeric
        if not sanitized[0].isalnum():
            sanitized = "a_" + sanitized
        if not sanitized[-1].isalnum():
            sanitized = sanitized + "_a"
        return sanitized

    def __init__(self, persist_directory="./chroma_db"):
        self.chromadb_client = chromadb.PersistentClient(path=persist_directory)
        self.collection = None
        self.current_doc_id = None

    def create_chunks(self, text, chunk_size=500, chunk_overlap=100):
        chunks = []
        start = 0
        text_length = len(text)
        while start < text_length:
            end = start + chunk_size
            if end < text_length:
                cutoff = text.rfind('\n', start, end)
                if cutoff == -1:
                    cutoff = text.rfind(' ', start, end)
                if cutoff != -1 and cutoff > start:
                    end = cutoff
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - chunk_overlap if end < text_length else text_length
        return chunks if chunks else [text]

    async def index_document(self, chunks, doc_id):
        self.current_doc_id = doc_id
        collection_name = self.sanitize_id(doc_id)
        self.collection = self.chromadb_client.get_or_create_collection(name=collection_name)
        non_empty = [c for c in chunks if c.strip()]
        if not non_empty:
            return 0

        model = await self._get_model()
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(None, lambda: model.encode(non_empty).tolist())

        ids = [f"{collection_name}_chunk_{i}" for i in range(len(non_empty))]
        self.collection.add(embeddings=embeddings, documents=non_empty, ids=ids)
        return len(non_empty)

    async def search(self, query, doc_id, top_k=3):
        collection_name = self.sanitize_id(doc_id)
        if self.collection is None or self.current_doc_id != doc_id:
            self.collection = self.chromadb_client.get_collection(name=collection_name)
            self.current_doc_id = doc_id

        model = await self._get_model()
        loop = asyncio.get_event_loop()
        query_embedding = await loop.run_in_executor(None, lambda: model.encode([query]).tolist())

        results = self.collection.query(query_embeddings=query_embedding, n_results=top_k)
        return results['documents'][0] if results and results['documents'] else []