"""Setup script for semantic parser - creates context database and computes embeddings"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.core.semantic.context_db import ContextDatabase
from src.core.semantic.embeddings import EmbeddingEngine, ContextEmbeddingManager


def setup_semantic_parser():
    """Initialize the semantic parser with contexts and embeddings"""

    print("RAGa Semantic Parser Setup")
    print("=" * 50)

    # Paths
    context_db_path = Path("data/contexts/music_contexts.json")
    embeddings_path = Path("data/contexts/embeddings.pkl")

    # Step 1: Create context database
    print("Creating context database...")
    db = ContextDatabase()

    original_count = len(db.contexts)

    # Add variations to reach ~100 contexts
    from src.core.semantic.context_db import MusicContext

    additional_contexts = [
        # Variations of existing contexts
        MusicContext(
            canonical_phrase="deep work flow state",
            energy=0.4, mood_focused=0.9, mood_calm=0.6,
            tempo="medium", vocal_preference=0.1,
            typical_genres=["minimal techno", "ambient", "binaural"],
            avoid_characteristics=["lyrics", "drops", "buildups"]
        ),
        MusicContext(
            canonical_phrase="vintage vinyl evening",
            energy=0.4, mood_nostalgic=0.8, mood_calm=0.6,
            tempo="medium", vocal_preference=0.7,
            typical_genres=["jazz", "soul", "motown"],
            avoid_characteristics=["modern", "electronic"]
        ),
        MusicContext(
            canonical_phrase="coffee shop ambiance",
            energy=0.3, mood_calm=0.7, mood_happy=0.5,
            social=0.7, tempo="medium", vocal_preference=0.4,
            typical_genres=["indie", "acoustic", "jazz"],
            avoid_characteristics=["loud", "aggressive"]
        ),
        MusicContext(
            canonical_phrase="midnight jazz lounge",
            energy=0.3, mood_romantic=0.6, mood_calm=0.8,
            tempo="slow", vocal_preference=0.6,
            typical_genres=["jazz", "blues", "soul"],
            avoid_characteristics=["upbeat", "electronic"]
        ),
        MusicContext(
            canonical_phrase="productivity power hour",
            energy=0.7, mood_focused=0.9, mood_energetic=0.7,
            tempo="fast", vocal_preference=0.3,
            typical_genres=["electronic", "techno", "trance"],
            avoid_characteristics=["slow", "sad"]
        )
    ]

    db.contexts.extend(additional_contexts)

    print(f"Created {len(db.contexts)} contexts (was {original_count})")

    # Save context database
    context_db_path.parent.mkdir(parents=True, exist_ok=True)
    db.save_to_file(context_db_path)
    print(f"Saved to: {context_db_path}")

    # Step 2: Compute embeddings
    print("Computing embeddings for all contexts...")
    engine = EmbeddingEngine()
    manager = ContextEmbeddingManager(engine)

    # Compute embeddings
    embeddings = manager.compute_context_embeddings(db.contexts)

    # Save embeddings
    manager.save_embeddings(embeddings_path)

    # Step 3: Test the system
    print("Testing the semantic system...")
    test_queries = [
        "late night coding vibes",
        "workout pump up music",
        "rainy day jazz"
    ]

    for query in test_queries:
        print(f"Query: '{query}'")
        results = manager.find_similar_contexts(query, top_k=3)
        for idx, sim, phrase in results:
            print(f"   - {phrase}: {sim:.3f}")

    print("Semantic parser setup complete!")
    print(f"Files created:")
    print(f"   - Context DB: {context_db_path}")
    print(f"   - Embeddings: {embeddings_path}")
    print(f" Ready to use in your playlist generator!")


if __name__ == "__main__":
    setup_semantic_parser()
