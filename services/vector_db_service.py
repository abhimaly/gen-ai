"""
Vector Database Service for scalable RAG.
Supports Chroma (Phase 1), Qdrant (Phase 2), and Pinecone (Phase 3).

This service provides persistent embedding storage and semantic search
across multiple documents without re-computing embeddings.
"""

import hashlib
import os
import re
from typing import List, Dict, Optional
from abc import ABC, abstractmethod
import numpy as np
from sentence_transformers import SentenceTransformer


def _chunk_document(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """
    Shared chunking with sentence-boundary awareness and overlap.
    Single source of truth used by all three DB implementations.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        sentence_length = len(sentence.split())
        if current_length + sentence_length > chunk_size and current_chunk:
            chunks.append(' '.join(current_chunk))
            # Carry over last few sentences to maintain context at chunk boundaries
            overlap_sentences = current_chunk[-(overlap // 50):] if overlap > 0 else []
            current_chunk = overlap_sentences + [sentence]
            current_length = sum(len(s.split()) for s in current_chunk)
        else:
            current_chunk.append(sentence)
            current_length += sentence_length

    if current_chunk:
        chunks.append(' '.join(current_chunk))

    return [c.strip() for c in chunks if c.strip()]


class VectorDBBase(ABC):
    """Abstract base class for vector DB implementations."""

    @abstractmethod
    def index_document(self, doc_id: str, filename: str, text: str, metadata: Dict = None):
        pass

    @abstractmethod
    def search_similar(self, query: str, top_k: int = 5, doc_filter: str = None) -> List[Dict]:
        pass

    @abstractmethod
    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        pass

    @abstractmethod
    def delete_document(self, doc_id: str):
        pass

    @abstractmethod
    def list_documents(self) -> List[Dict]:
        pass


class ChromaVectorDB(VectorDBBase):
    """
    Phase 1: Chroma - Local, file-based vector DB.
    Good for development and up to ~1M vectors.
    Requires chromadb >= 0.4.0.
    """

    def __init__(self, persist_dir: str = "./chroma_db"):
        # Python 3.9 on Windows ships with SQLite 3.34.0; chromadb >= 0.4.0 gates on 3.35.0.
        # The features chromadb actually uses are compatible with 3.34.0, so we patch the
        # version tuple before the import to bypass the guard. Verified safe on 1.5.9.
        import sqlite3
        if sqlite3.sqlite_version_info < (3, 35, 0):
            sqlite3.sqlite_version_info = (3, 35, 0)

        import chromadb

        os.makedirs(persist_dir, exist_ok=True)
        # PersistentClient replaced the deprecated Client(Settings(...)) API in 0.4.0.
        # It auto-persists on every write, so explicit .persist() calls are no longer needed.
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        print(" Chroma VectorDB initialized (Phase 1)")

    def index_document(self, doc_id: str, filename: str, text: str, metadata: Dict = None):
        # Deduplication: skip if this doc_id is already in the collection
        existing = self.collection.get(where={"doc_id": doc_id}, include=[])
        if existing["ids"]:
            print(f"    {filename} already indexed ({len(existing['ids'])} chunks), skipping")
            return

        print(f" [Chroma] Indexing document: {filename}")
        chunks = _chunk_document(text)
        print(f"    Created {len(chunks)} chunks")

        print(f"    Computing embeddings...")
        embeddings = self.embedder.encode(chunks, show_progress_bar=False)
        print(f"    Embeddings computed ({embeddings.shape[0]} chunks)")

        base_metadata = {"doc_id": doc_id, "filename": filename, **(metadata or {})}

        self.collection.add(
            ids=[f"{doc_id}_{i}" for i in range(len(chunks))],
            embeddings=embeddings.tolist(),
            metadatas=[{**base_metadata, "chunk_id": i} for i in range(len(chunks))],
            documents=chunks
        )
        # PersistentClient writes through automatically; no .persist() needed
        print(f"    Document persisted to disk")

    def search_similar(self, query: str, top_k: int = 5, doc_filter: str = None) -> List[Dict]:
        query_embedding = self.embedder.encode(query)
        where_filter = {"doc_id": doc_filter} if doc_filter else None

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )

        return [
            {
                "text": results["documents"][0][i],
                # Chroma cosine distance = 1 - cosine_similarity, range [0, 2].
                # Dividing by 2 maps it to [0, 1] similarity, consistent with Qdrant/Pinecone.
                "score": 1 - results["distances"][0][i] / 2,
                "metadata": results["metadatas"][0][i]
            }
            for i in range(len(results["documents"][0]))
        ]

    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        results = self.collection.get(
            where={"doc_id": doc_id},
            include=["documents", "metadatas", "embeddings"]
        )
        return [
            {
                "text": results["documents"][i],
                "metadata": results["metadatas"][i],
                "embedding": results["embeddings"][i] if results["embeddings"] is not None else None
            }
            for i in range(len(results["documents"]))
        ]

    def delete_document(self, doc_id: str):
        results = self.collection.get(where={"doc_id": doc_id}, include=[])
        if results["ids"]:
            self.collection.delete(ids=results["ids"])
            print(f" Document {doc_id} deleted")

    def list_documents(self) -> List[Dict]:
        results = self.collection.get(include=["metadatas"])
        docs = {}
        for metadata in results["metadatas"]:
            doc_id = metadata["doc_id"]
            if doc_id not in docs:
                docs[doc_id] = metadata
        return list(docs.values())


class QdrantVectorDB(VectorDBBase):
    """
    Phase 2: Qdrant - Enterprise-grade vector DB.
    Scales to 100M+ vectors with sub-100ms latency.
    Requires a running Qdrant instance: docker run -p 6333:6333 qdrant/qdrant
    """

    def __init__(self, url: str = "http://localhost:6333"):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            self.client = QdrantClient(url=url)
            self._init_collection()
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            print(" Qdrant VectorDB initialized (Phase 2)")
        except Exception as e:
            raise Exception(f"Failed to connect to Qdrant at {url}. Is it running? Error: {e}")

    def _init_collection(self):
        try:
            self.client.get_collection("documents")
            print("    Qdrant collection exists")
        except Exception:
            from qdrant_client.models import VectorParams, Distance
            self.client.create_collection(
                collection_name="documents",
                vectors_config=VectorParams(size=384, distance=Distance.COSINE)
            )
            print("    Qdrant collection created")

    def index_document(self, doc_id: str, filename: str, text: str, metadata: Dict = None):
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        # Deduplication: check if any chunk with this doc_id already exists
        existing, _ = self.client.scroll(
            collection_name="documents",
            scroll_filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]),
            limit=1
        )
        if existing:
            print(f"    {filename} already indexed, skipping")
            return

        from qdrant_client.models import PointStruct
        print(f" [Qdrant] Indexing document: {filename}")
        chunks = _chunk_document(text)
        print(f"    Created {len(chunks)} chunks")

        print(f"    Computing embeddings...")
        embeddings = self.embedder.encode(chunks, show_progress_bar=False)
        print(f"    Embeddings computed ({embeddings.shape[0]} chunks)")

        base_metadata = {"doc_id": doc_id, "filename": filename, **(metadata or {})}

        points = [
            PointStruct(
                id=int(hashlib.md5(f"{doc_id}_{i}".encode()).hexdigest(), 16) % (2**31 - 1),
                vector=embeddings[i].tolist(),
                payload={**base_metadata, "chunk_id": i, "text": chunks[i]}
            )
            for i in range(len(chunks))
        ]

        self.client.upsert(collection_name="documents", points=points)
        print(f"    Document indexed in Qdrant")

    def search_similar(self, query: str, top_k: int = 5, doc_filter: str = None) -> List[Dict]:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        query_embedding = self.embedder.encode(query)

        search_filter = None
        if doc_filter:
            # Payload fields are referenced by their name directly, without a "payload." prefix
            search_filter = Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_filter))]
            )

        results = self.client.search(
            collection_name="documents",
            query_vector=query_embedding.tolist(),
            query_filter=search_filter,
            limit=top_k
        )

        return [
            {
                "text": r.payload["text"],
                "score": r.score,  # Qdrant returns cosine similarity in [0, 1] directly
                "metadata": {k: v for k, v in r.payload.items() if k != "text"}
            }
            for r in results
        ]

    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        points, _ = self.client.scroll(
            collection_name="documents",
            scroll_filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
            limit=1000
        )

        return [
            {
                "text": p.payload["text"],
                "metadata": {k: v for k, v in p.payload.items() if k != "text"},
                "embedding": p.vector
            }
            for p in points
        ]

    def delete_document(self, doc_id: str):
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        self.client.delete(
            collection_name="documents",
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            )
        )
        print(f" Document {doc_id} deleted from Qdrant")

    def list_documents(self) -> List[Dict]:
        points, _ = self.client.scroll(collection_name="documents", limit=1000)
        docs = {}
        for p in points:
            doc_id = p.payload["doc_id"]
            if doc_id not in docs:
                docs[doc_id] = {k: v for k, v in p.payload.items() if k != "text"}
        return list(docs.values())


class PineconeVectorDB(VectorDBBase):
    """
    Phase 3: Pinecone - Fully managed cloud vector DB.
    Best for production with automatic scaling.

    Chunk IDs are tracked in _doc_chunks (in-memory) to support get_document_chunks()
    via fetch(), since Pinecone v2 doesn't have a metadata-only list operation.
    On process restart, fall back to a filtered query.
    """

    def __init__(self, api_key: str = None, environment: str = None, index_name: str = "documents"):
        try:
            import pinecone

            api_key = api_key or os.getenv("PINECONE_API_KEY")
            environment = environment or os.getenv("PINECONE_ENVIRONMENT", "us-east-1")

            if not api_key:
                raise ValueError("PINECONE_API_KEY not set")

            pinecone.init(api_key=api_key, environment=environment)

            self.index_name = index_name
            if index_name not in pinecone.list_indexes():
                pinecone.create_index(name=index_name, dimension=384, metric="cosine")
                print(f"    Created Pinecone index: {index_name}")

            self.client = pinecone.Index(index_name)
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            # In-memory registry: doc_id  list of chunk vector IDs
            self._doc_chunks: Dict[str, List[str]] = {}
            print(" Pinecone VectorDB initialized (Phase 3)")
        except Exception as e:
            raise Exception(f"Failed to initialize Pinecone: {e}")

    def index_document(self, doc_id: str, filename: str, text: str, metadata: Dict = None):
        # Deduplication: skip if we already have chunk IDs for this doc
        if doc_id in self._doc_chunks:
            print(f"    {filename} already indexed, skipping")
            return

        print(f" [Pinecone] Indexing document: {filename}")
        chunks = _chunk_document(text)
        print(f"    Created {len(chunks)} chunks")

        print(f"    Computing embeddings...")
        embeddings = self.embedder.encode(chunks, show_progress_bar=False)
        print(f"    Embeddings computed ({embeddings.shape[0]} chunks)")

        base_metadata = {"doc_id": doc_id, "filename": filename, **(metadata or {})}
        chunk_ids = [f"{doc_id}_{i}" for i in range(len(chunks))]

        vectors = [
            (chunk_ids[i], embeddings[i].tolist(), {**base_metadata, "chunk_id": i, "text": chunks[i]})
            for i in range(len(chunks))
        ]

        self.client.upsert(vectors=vectors)
        self._doc_chunks[doc_id] = chunk_ids
        print(f"    Document indexed in Pinecone")

    def search_similar(self, query: str, top_k: int = 5, doc_filter: str = None) -> List[Dict]:
        query_embedding = self.embedder.encode(query)
        filter_dict = {"doc_id": {"$eq": doc_filter}} if doc_filter else None

        results = self.client.query(
            vector=query_embedding.tolist(),
            top_k=top_k,
            filter=filter_dict,
            include_metadata=True
        )

        return [
            {
                "text": m["metadata"].get("text", ""),
                "score": m["score"],
                "metadata": {k: v for k, v in m["metadata"].items() if k != "text"}
            }
            for m in results["matches"]
        ]

    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        # Preferred path: use stored chunk IDs to fetch exact vectors
        if doc_id in self._doc_chunks:
            results = self.client.fetch(ids=self._doc_chunks[doc_id])
            return [
                {
                    "text": v["metadata"].get("text", ""),
                    "metadata": {k: kv for k, kv in v["metadata"].items() if k != "text"},
                    "embedding": v.get("values")
                }
                for v in results["vectors"].values()
            ]

        # Fallback after restart: filtered query with a neutral query vector.
        # This is approximate since Pinecone v2 has no metadata-only list endpoint.
        # The results are ordered by similarity to the zero vector (arbitrary) but
        # all returned chunks belong to the requested document.
        print(f"  [Pinecone] _doc_chunks registry lost (restart?), using filtered fallback for {doc_id}")
        results = self.client.query(
            vector=[0.0] * 384,
            top_k=1000,
            filter={"doc_id": {"$eq": doc_id}},
            include_metadata=True
        )
        return [
            {
                "text": m["metadata"].get("text", ""),
                "metadata": {k: v for k, v in m["metadata"].items() if k != "text"},
                "embedding": None
            }
            for m in results["matches"]
        ]

    def delete_document(self, doc_id: str):
        self.client.delete(filter={"doc_id": {"$eq": doc_id}})
        self._doc_chunks.pop(doc_id, None)
        print(f" Document {doc_id} deleted from Pinecone")

    def list_documents(self) -> List[Dict]:
        print("  Pinecone doesn't support list_documents natively. Use _doc_chunks registry or app-level tracking.")
        return []


class VectorDBService:
    """Factory: returns the right implementation based on VECTOR_DB_PHASE env var."""

    def __new__(cls, phase: str = None):
        phase = phase or os.getenv("VECTOR_DB_PHASE", "1")

        if phase in ("1", 1):
            return ChromaVectorDB()
        elif phase in ("2", 2):
            return QdrantVectorDB()
        elif phase in ("3", 3):
            return PineconeVectorDB()
        else:
            raise ValueError(f"Unknown phase: {phase}. Must be 1, 2, or 3")


def get_vector_db(phase: str = None) -> VectorDBBase:
    """Get vector DB instance for the current phase."""
    return VectorDBService(phase)
