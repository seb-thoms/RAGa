"""Embedding engine for semantic similarity"""
import pickle
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class EmbeddingEngine:
    """Handles all embedding operations for semantic understanding"""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Initialize the embedding engine with specified model"""
        print(f"Loading embedding model: {model_name}")
        start_time = time.time()

        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        load_time = time.time() - start_time
        print(f"Model loaded in {load_time:.2f}s")
        print(f"Embedding dimension: {self.embedding_dim}")

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text"""
        return self.model.encode(text, convert_to_numpy=True)

    def embed_texts(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """Generate embeddings for multiple texts"""
        return self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=show_progress
        )

    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings"""
        # Reshape to 2D arrays if needed
        if embedding1.ndim == 1:
            embedding1 = embedding1.reshape(1, -1)
        if embedding2.ndim == 1:
            embedding2 = embedding2.reshape(1, -1)

        return float(cosine_similarity(embedding1, embedding2)[0][0])

    def find_most_similar(
            self,
            query_embedding: np.ndarray,
            candidate_embeddings: np.ndarray,
            top_k: int = 3
    ) -> List[Tuple[int, float]]:
        """Find top-k most similar embeddings from candidates

        Returns:
            List of tuples (index, similarity_score) sorted by similarity
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        # Compute all similarities at once
        similarities = cosine_similarity(query_embedding, candidate_embeddings)[0]

        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        return [(int(idx), float(similarities[idx])) for idx in top_indices]

    def save_embeddings(self, embeddings: np.ndarray, filepath: Path):
        """Save embeddings to file"""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        np.save(filepath, embeddings)
        print(f"Saved embeddings to {filepath}")

    def load_embeddings(self, filepath: Path) -> np.ndarray:
        """Load embeddings from file"""
        embeddings = np.load(filepath)
        print(f"Loaded embeddings from {filepath}")
        return embeddings


class ContextEmbeddingManager:
    """Manages embeddings for the context database"""

    def __init__(self, embedding_engine: EmbeddingEngine):
        self.engine = embedding_engine
        self.context_embeddings = None
        self.context_phrases = []

    def compute_context_embeddings(self, contexts: List['MusicContext']) -> np.ndarray:
        """Compute embeddings for all contexts"""
        print(f"Computing embeddings for {len(contexts)} music contexts...")

        # Extract phrases
        self.context_phrases = [ctx.canonical_phrase for ctx in contexts]

        # Compute embeddings
        start_time = time.time()
        self.context_embeddings = self.engine.embed_texts(self.context_phrases)
        compute_time = time.time() - start_time

        print(f"Computed {len(contexts)} embeddings in {compute_time:.2f}s")
        print(f"Average time per embedding: {compute_time / len(contexts) * 1000:.1f}ms")

        # Update context objects with their embeddings
        for i, ctx in enumerate(contexts):
            ctx.embedding = self.context_embeddings[i]

        return self.context_embeddings

    def find_similar_contexts(
            self,
            query: str,
            top_k: int = 3
    ) -> List[Tuple[int, float, str]]:
        """Find contexts similar to the query

        Returns:
            List of tuples (index, similarity, canonical_phrase)
        """
        if self.context_embeddings is None:
            raise ValueError("Context embeddings not computed yet!")

        # Embed the query
        query_embedding = self.engine.embed_text(query)

        # Find similar contexts
        similar = self.engine.find_most_similar(
            query_embedding,
            self.context_embeddings,
            top_k
        )

        # Add canonical phrases
        results = [
            (idx, sim, self.context_phrases[idx])
            for idx, sim in similar
        ]

        return results

    def save_embeddings(self, filepath: Path):
        """Save computed embeddings"""
        if self.context_embeddings is None:
            raise ValueError("No embeddings to save!")

        data = {
            'embeddings': self.context_embeddings,
            'phrases': self.context_phrases
        }

        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

        print(f"Saved context embeddings to {filepath}")

    def load_embeddings(self, filepath: Path):
        """Load precomputed embeddings"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self.context_embeddings = data['embeddings']
        self.context_phrases = data['phrases']

        print(f"Loaded {len(self.context_phrases)} context embeddings")


# Test the embedding engine
if __name__ == "__main__":
    # Initialize engine
    engine = EmbeddingEngine()

    # Test single embedding
    test_text = "late night coding session with coffee"
    embedding = engine.embed_text(test_text)
    print(f"Test embedding shape: {embedding.shape}")

    # Test similarity
    text1 = "happy upbeat music"
    text2 = "joyful energetic songs"
    text3 = "sad melancholic tunes"

    emb1 = engine.embed_text(text1)
    emb2 = engine.embed_text(text2)
    emb3 = engine.embed_text(text3)

    sim_12 = engine.compute_similarity(emb1, emb2)
    sim_13 = engine.compute_similarity(emb1, emb3)

    print(f"Similarity scores:")
    print(f"'{text1}' vs '{text2}': {sim_12:.3f}")
    print(f"'{text1}' vs '{text3}': {sim_13:.3f}")
    print(f"Similar phrases have higher scores!")
