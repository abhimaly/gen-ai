"""
RAG (Retrieval-Augmented Generation) Service for semantic chunking and importance scoring.
Uses embeddings to identify and retrieve the most important document chunks.
"""

import re
from typing import List, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class RAGService:
    """Handles document chunking, embedding, and semantic importance scoring."""
    
    def __init__(self, embedder=None):
        """
        Initialize RAG service with an embedder.
        
        Args:
            embedder: Optional embedder object. If None, will be lazy-loaded on first use.
        """
        self._embedder = embedder
    
    @property
    def embedder(self):
        """Lazy-load embedder on first use to avoid unnecessary imports."""
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
        return self._embedder
    
    def chunk_document(self, text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
        """
        Split document into semantic chunks with overlap.
        Respects sentence boundaries rather than breaking mid-sentence.
        
        Args:
            text: Document text to chunk
            chunk_size: Target chunk size in words
            overlap: Overlap in words between consecutive chunks
            
        Returns:
            List of text chunks
        """
        # Split by sentences first to respect boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            
            if current_length + sentence_length > chunk_size and current_chunk:
                # Save current chunk
                chunk_text = ' '.join(current_chunk)
                chunks.append(chunk_text)
                
                # Keep some sentences for overlap
                overlap_sentences = current_chunk[-(overlap // 50):] if overlap > 0 else []
                current_chunk = overlap_sentences + [sentence]
                current_length = sum(len(s.split()) for s in current_chunk)
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        # Add final chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append(chunk_text)
        
        return [c.strip() for c in chunks if c.strip()]
    
    def score_chunks_by_importance(
        self, 
        chunks: List[str], 
        num_top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Score chunks by importance using semantic embeddings.
        
        Strategy: Calculate document theme as average of all chunk embeddings,
        then score each chunk by cosine similarity to the theme.
        
        Args:
            chunks: List of text chunks
            num_top_k: Number of top chunks to return
            
        Returns:
            List of (chunk_text, importance_score) tuples, sorted by score descending
        """
        if not chunks:
            return []
        
        # Embed all chunks
        embeddings = self.embedder.encode(chunks, convert_to_tensor=False)
        
        # Document theme = average of all embeddings
        theme_embedding = np.mean(embeddings, axis=0)
        
        # Score each chunk by similarity to theme
        scores = cosine_similarity([theme_embedding], embeddings)[0]
        
        # Get top-K indices sorted by score (descending)
        num_return = min(num_top_k, len(chunks))
        top_indices = np.argsort(scores)[-num_return:][::-1]
        
        return [
            (chunks[i], float(scores[i])) 
            for i in top_indices 
            if chunks[i].strip()
        ]
    
    def extract_entities(self, text: str) -> dict:
        """
        Extract key entities from document: people, organizations, dates, numbers, key terms.
        
        Args:
            text: Document text
            
        Returns:
            Dictionary with extracted entities categorized by type
        """
        entities = {
            "people": [],
            "organizations": [],
            "dates": [],
            "numbers": [],
            "key_terms": []
        }
        
        # People: Titles followed by names (Mr., Dr., Prof., etc.)
        people_pattern = r'(?:Mr|Ms|Dr|Prof|CEO|COO|CFO|CTO|VP|President|Chairman)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)'
        people = re.findall(people_pattern, text)
        entities["people"] = list(set(people))[:10]
        
        # Organizations: Capitalized phrases with Corp, Inc, LLC, etc.
        org_pattern = r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:Corp|Inc|LLC|Ltd|Inc\.|Co\.|Company|Group|Foundation)'
        orgs = re.findall(org_pattern, text)
        entities["organizations"] = list(set(orgs))[:10]
        
        # Dates: Multiple formats
        date_pattern = r'\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{1,2}-\d{1,2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}'
        dates = re.findall(date_pattern, text)
        entities["dates"] = list(set(dates))[:10]
        
        # Numbers: Currency, percentages, large numbers
        number_pattern = r'\$[\d,]+(?:\.\d{2})?|\d+(?:,\d{3})*(?:\.\d+)?%?|\b\d{1,3}(?:,\d{3})+\b'
        numbers = re.findall(number_pattern, text)
        # Filter duplicates and keep top 15
        entities["numbers"] = list(set(numbers))[:15]
        
        # Key terms: Multi-word capitalized phrases (potential domain terms)
        key_terms_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\b'
        key_terms = re.findall(key_terms_pattern, text)
        # Remove common words, keep meaningful ones
        common_words = {'The', 'This', 'That', 'It', 'As', 'For', 'In', 'On', 'At', 'To', 'From'}
        key_terms = [kt for kt in key_terms if kt not in common_words]
        entities["key_terms"] = list(set(key_terms))[:15]
        
        return entities
    
    def infer_document_type(self, text: str) -> str:
        """
        Infer the type of document from its content.
        
        Args:
            text: Document text
            
        Returns:
            Inferred document type string
        """
        text_lower = text.lower()
        text_first_1000 = text_lower[:1000]
        
        # Check for research paper indicators
        if any(word in text_first_1000 for word in ['abstract', 'methodology', 'research question', 'hypothesis', 'literature']):
            return "research paper"
        
        # Technical document indicators
        if any(word in text_first_1000 for word in ['architecture', 'implementation', 'algorithm', 'code', 'api', 'database']):
            return "technical documentation"
        
        # Financial indicators
        if any(word in text_lower for word in ['revenue', 'profit', 'quarterly', 'financial', 'fiscal', 'earnings']):
            return "financial report"
        
        # Legal indicators
        if any(word in text_lower for word in ['agreement', 'contract', 'hereby', 'party', 'clause', 'liability']):
            return "legal document"
        
        # Marketing/Sales indicators
        if any(word in text_first_1000 for word in ['product', 'market', 'customer', 'sales', 'marketing', 'campaign']):
            return "marketing document"
        
        # News/Press release indicators
        if any(word in text_first_1000 for word in ['announced', 'press release', 'news', 'statement', 'spokesperson']):
            return "news article"
        
        return "document"
