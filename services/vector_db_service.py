"""
Vector Database Service for scalable RAG.
Supports Chroma (Phase 1), Qdrant (Phase 2), and Pinecone (Phase 3).

This service provides persistent embedding storage and semantic search
across multiple documents without re-computing embeddings.
"""

import hashlib
import os
import re
from typing import List, Dict, Optional, Tuple
from abc import ABC, abstractmethod
import numpy as np
from sentence_transformers import SentenceTransformer


class VectorDBBase(ABC):
    """Abstract base class for vector DB implementations."""
    
    @abstractmethod
    def index_document(self, doc_id: str, filename: str, text: str, metadata: Dict = None):
        """Index a document."""
        pass
    
    @abstractmethod
    def search_similar(self, query: str, top_k: int = 5, doc_filter: str = None) -> List[Dict]:
        """Search for similar chunks."""
        pass
    
    @abstractmethod
    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        """Retrieve all chunks for a specific document."""
        pass
    
    @abstractmethod
    def delete_document(self, doc_id: str):
        """Delete a document and its embeddings."""
        pass
    
    @abstractmethod
    def list_documents(self) -> List[Dict]:
        """List all indexed documents."""
        pass


class ChromaVectorDB(VectorDBBase):
    """
    Phase 1: Chroma - Local, file-based vector DB
    Easiest for development, good for 1M vectors
    """
    
    def __init__(self, persist_dir: str = "./chroma_db"):
        """Initialize Chroma client with persistence."""
        import chromadb
        from chromadb.config import Settings
        
        # Create persistence directory
        os.makedirs(persist_dir, exist_ok=True)
        
        # Initialize Chroma with persistence
        settings = Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_dir,
            anonymized_telemetry=False
        )
        
        self.client = chromadb.Client(settings)
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        print("✅ Chroma VectorDB initialized (Phase 1)")
    
    def index_document(self, doc_id: str, filename: str, text: str, metadata: Dict = None):
        """Index document to Chroma with persistent storage."""
        print(f"📝 [Chroma] Indexing document: {filename}")
        
        # Chunk document
        chunks = self._chunk_document(text)
        print(f"   ✓ Created {len(chunks)} chunks")
        
        # Compute embeddings (stored in memory + persisted to disk)
        print(f"   ⏳ Computing embeddings...")
        embeddings = self.embedder.encode(chunks, show_progress_bar=False)
        print(f"   ✓ Embeddings computed ({embeddings.shape[0]} chunks)")
        
        # Prepare metadata
        base_metadata = {
            "doc_id": doc_id,
            "filename": filename,
            **(metadata or {})
        }
        
        # Store in Chroma
        self.collection.add(
            ids=[f"{doc_id}_{i}" for i in range(len(chunks))],
            embeddings=embeddings.tolist(),
            metadatas=[
                {**base_metadata, "chunk_id": i}
                for i in range(len(chunks))
            ],
            documents=chunks
        )
        
        # Persist to disk
        self.client.persist()
        print(f"   ✓ Document persisted to disk")
    
    def search_similar(self, query: str, top_k: int = 5, doc_filter: str = None) -> List[Dict]:
        """Search across indexed documents (instant - uses stored embeddings)."""
        # Compute query embedding
        query_embedding = self.embedder.encode(query)
        
        # Search with optional filtering
        where_filter = {"doc_id": doc_filter} if doc_filter else None
        
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        # Convert to standard format
        return [
            {
                "text": results["documents"][0][i],
                "score": 1 - (results["distances"][0][i] / 2),  # Convert distance to similarity
                "metadata": results["metadatas"][0][i]
            }
            for i in range(len(results["documents"][0]))
        ]
    
    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        """Get all chunks for a document."""
        results = self.collection.get(
            where={"doc_id": doc_id},
            include=["documents", "metadatas", "embeddings"]
        )
        
        return [
            {
                "text": results["documents"][i],
                "metadata": results["metadatas"][i],
                "embedding": results["embeddings"][i] if results["embeddings"] else None
            }
            for i in range(len(results["documents"]))
        ]
    
    def delete_document(self, doc_id: str):
        """Delete a document from Chroma."""
        # Get all IDs for this document
        results = self.collection.get(
            where={"doc_id": doc_id},
            include=[]
        )
        
        if results["ids"]:
            self.collection.delete(ids=results["ids"])
            self.client.persist()
            print(f"✓ Document {doc_id} deleted")
    
    def list_documents(self) -> List[Dict]:
        """List all indexed documents."""
        results = self.collection.get(include=["metadatas"])
        
        # Group by doc_id
        docs = {}
        for metadata in results["metadatas"]:
            doc_id = metadata["doc_id"]
            if doc_id not in docs:
                docs[doc_id] = metadata
        
        return list(docs.values())
    
    def _chunk_document(self, text: str, chunk_size: int = 300) -> List[str]:
        """Semantic chunking."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return [c.strip() for c in chunks if c.strip()]


class QdrantVectorDB(VectorDBBase):
    """
    Phase 2: Qdrant - Enterprise-grade vector DB
    Scales to 100M+ vectors, supports complex filtering
    """
    
    def __init__(self, url: str = "http://localhost:6333"):
        """Initialize Qdrant client."""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
            
            self.client = QdrantClient(url=url)
            self.Distance = Distance
            self.VectorParams = VectorParams
            
            # Initialize collection
            self._init_collection()
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            print("✅ Qdrant VectorDB initialized (Phase 2)")
        except Exception as e:
            raise Exception(f"Failed to connect to Qdrant at {url}. Is it running? Error: {e}")
    
    def _init_collection(self):
        """Initialize Qdrant collection if it doesn't exist."""
        try:
            self.client.get_collection("documents")
            print("   ✓ Qdrant collection exists")
        except:
            from qdrant_client.models import VectorParams, Distance
            self.client.create_collection(
                collection_name="documents",
                vectors_config=VectorParams(
                    size=384,  # all-MiniLM-L6-v2 embedding size
                    distance=Distance.COSINE
                )
            )
            print("   ✓ Qdrant collection created")
    
    def index_document(self, doc_id: str, filename: str, text: str, metadata: Dict = None):
        """Index document to Qdrant."""
        from qdrant_client.models import PointStruct
        
        print(f"📝 [Qdrant] Indexing document: {filename}")
        
        # Chunk document
        chunks = self._chunk_document(text)
        print(f"   ✓ Created {len(chunks)} chunks")
        
        # Compute embeddings
        print(f"   ⏳ Computing embeddings...")
        embeddings = self.embedder.encode(chunks, show_progress_bar=False)
        print(f"   ✓ Embeddings computed ({embeddings.shape[0]} chunks)")
        
        # Prepare metadata
        base_metadata = {
            "doc_id": doc_id,
            "filename": filename,
            **(metadata or {})
        }
        
        # Create points for Qdrant
        points = [
            PointStruct(
                id=int(hashlib.md5(f"{doc_id}_{i}".encode()).hexdigest(), 16) % (2**31 - 1),
                vector=embeddings[i].tolist(),
                payload={
                    **base_metadata,
                    "chunk_id": i,
                    "text": chunks[i]
                }
            )
            for i in range(len(chunks))
        ]
        
        # Upsert to Qdrant
        self.client.upsert(
            collection_name="documents",
            points=points
        )
        print(f"   ✓ Document indexed in Qdrant")
    
    def search_similar(self, query: str, top_k: int = 5, doc_filter: str = None) -> List[Dict]:
        """Search across Qdrant (instant - no re-embedding)."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        
        # Compute query embedding
        query_embedding = self.embedder.encode(query)
        
        # Build filter for document
        search_filter = None
        if doc_filter:
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="payload.doc_id",
                        match=MatchValue(value=doc_filter)
                    )
                ]
            )
        
        # Search
        results = self.client.search(
            collection_name="documents",
            query_vector=query_embedding.tolist(),
            query_filter=search_filter,
            limit=top_k
        )
        
        return [
            {
                "text": result.payload["text"],
                "score": result.score,
                "metadata": {k: v for k, v in result.payload.items() if k != "text"}
            }
            for result in results
        ]
    
    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        """Get all chunks for a document from Qdrant."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        
        scroll_filter = Filter(
            must=[
                FieldCondition(
                    key="payload.doc_id",
                    match=MatchValue(value=doc_id)
                )
            ]
        )
        
        points, _ = self.client.scroll(
            collection_name="documents",
            scroll_filter=scroll_filter,
            limit=1000
        )
        
        return [
            {
                "text": point.payload["text"],
                "metadata": {k: v for k, v in point.payload.items() if k != "text"},
                "embedding": point.vector
            }
            for point in points
        ]
    
    def delete_document(self, doc_id: str):
        """Delete document from Qdrant."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        
        self.client.delete(
            collection_name="documents",
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="payload.doc_id",
                        match=MatchValue(value=doc_id)
                    )
                ]
            )
        )
        print(f"✓ Document {doc_id} deleted from Qdrant")
    
    def list_documents(self) -> List[Dict]:
        """List all indexed documents."""
        points, _ = self.client.scroll(
            collection_name="documents",
            limit=1000
        )
        
        # Group by doc_id
        docs = {}
        for point in points:
            doc_id = point.payload["doc_id"]
            if doc_id not in docs:
                docs[doc_id] = {k: v for k, v in point.payload.items() if k != "text"}
        
        return list(docs.values())
    
    def _chunk_document(self, text: str, chunk_size: int = 300) -> List[str]:
        """Semantic chunking."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return [c.strip() for c in chunks if c.strip()]


class PineconeVectorDB(VectorDBBase):
    """
    Phase 3: Pinecone - Fully managed cloud vector DB
    Best for production, automatic scaling, enterprise features
    """
    
    def __init__(self, api_key: str = None, environment: str = None, index_name: str = "documents"):
        """Initialize Pinecone client."""
        try:
            import pinecone
            
            api_key = api_key or os.getenv("PINECONE_API_KEY")
            environment = environment or os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
            
            if not api_key:
                raise ValueError("PINECONE_API_KEY not set")
            
            # Initialize Pinecone
            pinecone.init(api_key=api_key, environment=environment)
            
            # Get or create index
            self.index_name = index_name
            if index_name not in pinecone.list_indexes():
                pinecone.create_index(
                    name=index_name,
                    dimension=384,  # all-MiniLM-L6-v2
                    metric="cosine"
                )
                print(f"   ✓ Created Pinecone index: {index_name}")
            
            self.client = pinecone.Index(index_name)
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            print("✅ Pinecone VectorDB initialized (Phase 3)")
        except Exception as e:
            raise Exception(f"Failed to initialize Pinecone: {e}")
    
    def index_document(self, doc_id: str, filename: str, text: str, metadata: Dict = None):
        """Index document to Pinecone."""
        print(f"📝 [Pinecone] Indexing document: {filename}")
        
        # Chunk document
        chunks = self._chunk_document(text)
        print(f"   ✓ Created {len(chunks)} chunks")
        
        # Compute embeddings
        print(f"   ⏳ Computing embeddings...")
        embeddings = self.embedder.encode(chunks, show_progress_bar=False)
        print(f"   ✓ Embeddings computed ({embeddings.shape[0]} chunks)")
        
        # Prepare metadata
        base_metadata = {
            "doc_id": doc_id,
            "filename": filename,
            **(metadata or {})
        }
        
        # Create vectors for Pinecone
        vectors = [
            (
                f"{doc_id}_{i}",
                embeddings[i].tolist(),
                {
                    **base_metadata,
                    "chunk_id": i,
                    "text": chunks[i]
                }
            )
            for i in range(len(chunks))
        ]
        
        # Upsert to Pinecone (batch)
        self.client.upsert(vectors=vectors)
        print(f"   ✓ Document indexed in Pinecone")
    
    def search_similar(self, query: str, top_k: int = 5, doc_filter: str = None) -> List[Dict]:
        """Search across Pinecone (instant - no re-embedding)."""
        # Compute query embedding
        query_embedding = self.embedder.encode(query)
        
        # Build filter for document
        filter_dict = None
        if doc_filter:
            filter_dict = {"doc_id": {"$eq": doc_filter}}
        
        # Search
        results = self.client.query(
            vector=query_embedding.tolist(),
            top_k=top_k,
            filter=filter_dict,
            include_metadata=True
        )
        
        return [
            {
                "text": match["metadata"].get("text", ""),
                "score": match["score"],
                "metadata": {k: v for k, v in match["metadata"].items() if k != "text"}
            }
            for match in results["matches"]
        ]
    
    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        """Get all chunks for a document from Pinecone."""
        # Query with doc_id filter
        results = self.client.query(
            vector=[0.0] * 384,  # Dummy vector
            top_k=1000,
            filter={"doc_id": {"$eq": doc_id}},
            include_metadata=True,
            include_vectors=True
        )
        
        return [
            {
                "text": match["metadata"].get("text", ""),
                "metadata": {k: v for k, v in match["metadata"].items() if k != "text"},
                "embedding": match.get("values")
            }
            for match in results["matches"]
        ]
    
    def delete_document(self, doc_id: str):
        """Delete document from Pinecone."""
        # Delete all chunks with this doc_id
        self.client.delete(filter={"doc_id": {"$eq": doc_id}})
        print(f"✓ Document {doc_id} deleted from Pinecone")
    
    def list_documents(self) -> List[Dict]:
        """List all indexed documents."""
        # This is a limitation of Pinecone - can't easily list all docs
        # Would need application-level tracking
        print("⚠️  Pinecone doesn't support list_documents. Use your own tracking.")
        return []
    
    def _chunk_document(self, text: str, chunk_size: int = 300) -> List[str]:
        """Semantic chunking."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return [c.strip() for c in chunks if c.strip()]


class VectorDBService:
    """
    Unified Vector DB Service with phase switching.
    Use environment variable to select which phase to run.
    """
    
    def __new__(cls, phase: str = None):
        """Factory pattern - select implementation based on phase."""
        phase = phase or os.getenv("VECTOR_DB_PHASE", "1")
        
        if phase == "1" or phase == 1:
            return ChromaVectorDB()
        elif phase == "2" or phase == 2:
            return QdrantVectorDB()
        elif phase == "3" or phase == 3:
            return PineconeVectorDB()
        else:
            raise ValueError(f"Unknown phase: {phase}. Must be 1, 2, or 3")


# Utility function for easy initialization
def get_vector_db(phase: str = None) -> VectorDBBase:
    """Get vector DB instance for current phase."""
    return VectorDBService(phase)
