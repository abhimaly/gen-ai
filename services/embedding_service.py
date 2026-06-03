"""
Embedding Service for semantic similarity and document analysis.
Provides semantic search capabilities on top of embeddings.
"""

from typing import List, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class EmbeddingService:
    """
    Manages embeddings for semantic similarity searches and analysis.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding service.
        
        Args:
            model_name: HuggingFace sentence-transformer model name
        """
        self.model_name = model_name
        self._embedder = None
    
    @property
    def embedder(self):
        """Lazy-load embedder on first use."""
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.model_name)
        return self._embedder
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            Numpy array of shape (len(texts), embedding_dim)
        """
        return self.embedder.encode(texts, convert_to_tensor=False)
    
    def find_most_similar(
        self, 
        query: str, 
        texts: List[str], 
        top_k: int = 3,
        threshold: float = 0.0
    ) -> List[Tuple[str, float]]:
        """
        Find most similar texts to a query using cosine similarity.
        
        Args:
            query: Query text
            texts: List of candidate texts
            top_k: Number of top results to return
            threshold: Minimum similarity score (0.0 to 1.0)
            
        Returns:
            List of (text, similarity_score) tuples sorted by similarity descending
        """
        if not texts:
            return []
        
        query_embedding = self.embedder.encode([query], convert_to_tensor=False)
        text_embeddings = self.embedder.encode(texts, convert_to_tensor=False)
        
        # Calculate similarities
        scores = cosine_similarity(query_embedding, text_embeddings)[0]
        
        # Filter by threshold and get top-k
        results = [(texts[i], float(scores[i])) for i in range(len(texts)) if scores[i] >= threshold]
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:top_k]
    
    def find_similar_pairs(
        self,
        texts: List[str],
        threshold: float = 0.7
    ) -> List[Tuple[int, int, float]]:
        """
        Find similar text pairs in a list.
        
        Args:
            texts: List of texts
            threshold: Minimum similarity score
            
        Returns:
            List of (index1, index2, similarity) tuples for similar pairs
        """
        if len(texts) < 2:
            return []
        
        embeddings = self.embedder.encode(texts, convert_to_tensor=False)
        similarities = cosine_similarity(embeddings)
        
        # Find pairs above threshold (avoid duplicates)
        pairs = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                score = float(similarities[i][j])
                if score >= threshold:
                    pairs.append((i, j, score))
        
        # Sort by similarity descending
        pairs.sort(key=lambda x: x[2], reverse=True)
        return pairs
    
    def cluster_texts(
        self,
        texts: List[str],
        threshold: float = 0.5
    ) -> List[List[int]]:
        """
        Group similar texts into clusters based on embedding similarity.
        
        Args:
            texts: List of texts
            threshold: Minimum similarity to be in same cluster
            
        Returns:
            List of clusters, where each cluster is a list of text indices
        """
        if not texts:
            return []
        
        embeddings = self.embedder.encode(texts, convert_to_tensor=False)
        similarities = cosine_similarity(embeddings)
        
        # Simple clustering: start with each text in its own cluster
        clusters = [[i] for i in range(len(texts))]
        merged = True
        
        # Merge clusters if any pair has similarity >= threshold
        while merged:
            merged = False
            new_clusters = []
            used = set()
            
            for i, cluster_i in enumerate(clusters):
                if i in used:
                    continue
                
                merged_cluster = set(cluster_i)
                
                for j, cluster_j in enumerate(clusters):
                    if j <= i or j in used:
                        continue
                    
                    # Check if any pair between clusters has high similarity
                    max_sim = 0.0
                    for idx_i in cluster_i:
                        for idx_j in cluster_j:
                            max_sim = max(max_sim, similarities[idx_i][idx_j])
                    
                    if max_sim >= threshold:
                        merged_cluster.update(cluster_j)
                        used.add(j)
                        merged = True
                
                new_clusters.append(sorted(list(merged_cluster)))
            
            clusters = new_clusters
        
        return clusters
