"""Semantic parser that understands music requests using embeddings and LLM fallback"""
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

from src.core.models import PlaylistContext, MoodType
from src.core.semantic.context_db import ContextDatabase, MusicContext
from src.core.semantic.embeddings import EmbeddingEngine, ContextEmbeddingManager
from src.llm.ollama_client import OllamaClient


class SemanticContextParser:
    """Parse natural language music requests using semantic understanding"""

    def __init__(
            self,
            context_db_path: Optional[Path] = None,
            embeddings_path: Optional[Path] = None,
            similarity_threshold: float = 0.6,
            llm_client: Optional[OllamaClient] = None
    ):
        """Initialize the semantic parser

        Args:
            context_db_path: Path to context database JSON
            embeddings_path: Path to precomputed embeddings
            similarity_threshold: Minimum similarity for direct match (default 0.6)
            llm_client: Optional LLM client for fallback
        """
        self.similarity_threshold = similarity_threshold

        # Initialize components
        self.embedding_engine = EmbeddingEngine()
        self.context_db = ContextDatabase()
        self.embedding_manager = ContextEmbeddingManager(self.embedding_engine)
        self.llm_client = llm_client or OllamaClient()

        # Load or compute embeddings
        self._initialize_embeddings(context_db_path, embeddings_path)

    def _initialize_embeddings(
            self,
            context_db_path: Optional[Path],
            embeddings_path: Optional[Path]
    ):
        """Load context database and embeddings"""
        # Load context database
        if context_db_path and context_db_path.exists():
            self.context_db.load_from_file(context_db_path)
            print(f"Loaded {len(self.context_db.contexts)} contexts from {context_db_path}")
        else:
            print(f"Using default {len(self.context_db.contexts)} contexts")

        # Load or compute embeddings
        if embeddings_path and embeddings_path.exists():
            self.embedding_manager.load_embeddings(embeddings_path)
        else:
            print("Computing context embeddings...")
            self.embedding_manager.compute_context_embeddings(self.context_db.contexts)

            # Save for future use
            if embeddings_path:
                self.embedding_manager.save_embeddings(embeddings_path)

    def parse(self, prompt: str) -> PlaylistContext:
        """Parse a music request into structured context"""
        print(f"Parsing: '{prompt}'")
        start_time = time.time()

        # Find similar contexts
        similar_contexts = self.embedding_manager.find_similar_contexts(prompt, top_k=3)

        # Check if we have a good match
        best_similarity = similar_contexts[0][1]

        if best_similarity >= self.similarity_threshold:
            # Use embedding-based understanding
            context = self._parse_via_embeddings(prompt, similar_contexts)
            parse_method = "embedding_match"
        else:
            # Fallback to LLM interpretation
            context = self._parse_via_llm(prompt, similar_contexts)
            parse_method = "llm_fallback"

        # Add metadata
        parse_time = time.time() - start_time
        context.parsing_notes.append(f"Parse method: {parse_method}")
        context.parsing_notes.append(f"Parse time: {parse_time:.2f}s")

        print(f"Parsed in {parse_time:.2f}s using {parse_method}")

        return context

    def _parse_via_embeddings(
            self,
            prompt: str,
            similar_contexts: List[Tuple[int, float, str]]
    ) -> PlaylistContext:
        """Parse using embedding similarity matches"""
        print(f"Using embedding matches (similarity: {similar_contexts[0][1]:.3f})")

        # Get the actual context objects
        contexts_with_scores = []
        for idx, similarity, phrase in similar_contexts:
            if similarity >= 0.5:  # Only consider reasonably similar contexts
                ctx = self.context_db.contexts[idx]
                contexts_with_scores.append((ctx, similarity))
                print(f"  - {phrase}: {similarity:.3f}")

        # Blend contexts based on similarity
        blended_context = self._blend_contexts(contexts_with_scores)

        # Convert to PlaylistContext
        playlist_context = self._convert_to_playlist_context(
            prompt,
            blended_context,
            contexts_with_scores
        )

        return playlist_context

    def _parse_via_llm(
            self,
            prompt: str,
            similar_contexts: List[Tuple[int, float, str]]
    ) -> PlaylistContext:
        """Parse using LLM when embedding similarity is low"""
        print(f"Using LLM fallback (best similarity: {similar_contexts[0][1]:.3f})")

        # Construct prompt for LLM
        llm_prompt = self._build_llm_prompt(prompt, similar_contexts)

        # Get LLM interpretation
        result = self.llm_client.generate(
            prompt=llm_prompt,
            temperature=0.3,  # Low temperature for consistent parsing
            max_tokens=500
        )

        if not result["success"]:
            # Fallback to best embedding match if LLM fails
            print(f"LLM failed: {result['error']}")
            return self._parse_via_embeddings(prompt, similar_contexts)

        # Parse LLM response
        try:
            interpretation = self._parse_llm_response(result["response"])

            # Create context from interpretation
            context = PlaylistContext(
                original_prompt=prompt,
                confidence_score=0.7  # Lower confidence for LLM interpretation
            )

            # Apply interpreted attributes
            self._apply_llm_interpretation(context, interpretation)

            # Add similar contexts as reference
            context.parsing_notes.append(
                f"LLM interpretation with reference to: {similar_contexts[0][2]}"
            )

            return context

        except Exception as e:
            print(f"Failed to parse LLM response: {e}")
            # Fallback to embedding match
            return self._parse_via_embeddings(prompt, similar_contexts)

    def _blend_contexts(
            self,
            contexts_with_scores: List[Tuple[MusicContext, float]]
    ) -> MusicContext:
        """Blend multiple contexts based on similarity scores"""
        if len(contexts_with_scores) == 1:
            return contexts_with_scores[0][0]

        # Calculate weights (normalize similarities)
        total_sim = sum(score for _, score in contexts_with_scores)
        weights = [score / total_sim for _, score in contexts_with_scores]

        # Create blended context
        blended = MusicContext(canonical_phrase="blended_context")

        # Blend numeric attributes
        numeric_attrs = ['energy', 'focus', 'social', 'vocal_preference',
                         'mood_calm', 'mood_energetic', 'mood_happy',
                         'mood_melancholic', 'mood_focused', 'mood_angry',
                         'mood_romantic', 'mood_uplifting']

        for attr in numeric_attrs:
            weighted_sum = sum(
                getattr(ctx, attr) * weight
                for (ctx, _), weight in zip(contexts_with_scores, weights)
            )
            setattr(blended, attr, round(weighted_sum, 2))

        # Combine genres (frequency-based)
        genre_counts = {}
        for (ctx, _), weight in zip(contexts_with_scores, weights):
            for genre in ctx.typical_genres:
                genre_counts[genre] = genre_counts.get(genre, 0) + weight

        # Take genres that appear in multiple contexts or have high weight
        blended.typical_genres = [
            genre for genre, count in genre_counts.items()
            if count >= 0.3
        ]

        # Tempo: take the most common
        tempos = [ctx.tempo for ctx, _ in contexts_with_scores]
        blended.tempo = max(set(tempos), key=tempos.count)

        # Avoid characteristics: union of all
        avoid_set = set()
        for ctx, _ in contexts_with_scores:
            avoid_set.update(ctx.avoid_characteristics)
        blended.avoid_characteristics = list(avoid_set)

        return blended

    def _convert_to_playlist_context(
            self,
            prompt: str,
            music_context: MusicContext,
            matched_contexts: List[Tuple[MusicContext, float]]
    ) -> PlaylistContext:
        """Convert MusicContext to PlaylistContext"""
        context = PlaylistContext(original_prompt=prompt)

        # Map energy level
        context.energy_level = music_context.energy

        # Map primary mood (highest score)
        mood_scores = music_context.get_mood_vector()
        if mood_scores:
            sorted_moods = sorted(mood_scores.items(), key=lambda x: x[1], reverse=True)
            if sorted_moods[0][1] > 0.3:  # Only if significant
                try:
                    context.primary_mood = MoodType(sorted_moods[0][0])
                except ValueError:
                    pass

            if len(sorted_moods) > 1 and sorted_moods[1][1] > 0.3:
                try:
                    context.secondary_mood = MoodType(sorted_moods[1][0])
                except ValueError:
                    pass

        # Map genres
        context.genres = music_context.typical_genres

        # Map tempo
        context.tempo_preference = music_context.tempo

        # Map instrumental preference
        context.instrumental_preference = music_context.vocal_preference

        # Map avoid characteristics
        context.avoid_characteristics = music_context.avoid_characteristics

        # Set confidence based on similarity
        if matched_contexts:
            context.confidence_score = matched_contexts[0][1]

        # Add parsing notes
        if len(matched_contexts) > 1:
            context.parsing_notes.append(
                f"Blended {len(matched_contexts)} contexts: " +
                ", ".join([f"{c[0].canonical_phrase} ({c[1]:.2f})" for c in matched_contexts[:3]])
            )
        else:
            context.parsing_notes.append(
                f"Matched: {matched_contexts[0][0].canonical_phrase} ({matched_contexts[0][1]:.2f})"
            )

        return context

    def _build_llm_prompt(
            self,
            user_prompt: str,
            similar_contexts: List[Tuple[int, float, str]]
    ) -> str:
        """Build prompt for LLM interpretation"""
        return f"""Analyze this music request and extract musical characteristics:
"{user_prompt}"

Similar contexts for reference:
{chr(10).join([f"- {phrase} (similarity: {sim:.2f})" for _, sim, phrase in similar_contexts[:3]])}

Extract the following information:
1. Primary mood (calm/energetic/happy/melancholic/focused/angry/romantic/uplifting)
2. Energy level (0.0 to 1.0)
3. Preferred vocal level (0.0=fully instrumental to 1.0=vocal-heavy)
4. Tempo preference (slow/medium/fast)
5. 3-5 relevant music genres
6. Any characteristics to avoid

Respond in JSON format:
{{
    "mood": "primary mood",
    "energy": 0.5,
    "vocal_preference": 0.5,
    "tempo": "medium",
    "genres": ["genre1", "genre2"],
    "avoid": ["characteristic1"]
}}"""

    def _parse_llm_response(self, response: str) -> Dict:
        """Parse LLM JSON response"""
        # Try to extract JSON from response
        try:
            # Find JSON in response
            start = response.find('{')
            end = response.rfind('}') + 1
            if start >= 0 and end > start:
                json_str = response[start:end]
                return json.loads(json_str)
        except:
            pass

        # If JSON parsing fails, try to extract manually
        interpretation = {
            "mood": "calm",
            "energy": 0.5,
            "vocal_preference": 0.5,
            "tempo": "medium",
            "genres": [],
            "avoid": []
        }

        # Basic extraction logic
        lines = response.lower().split('\n')
        for line in lines:
            if 'mood' in line and ':' in line:
                mood = line.split(':')[1].strip().strip('"')
                if mood in ["calm", "energetic", "happy", "melancholic", "focused"]:
                    interpretation["mood"] = mood
            elif 'energy' in line and ':' in line:
                try:
                    energy = float(line.split(':')[1].strip())
                    interpretation["energy"] = max(0, min(1, energy))
                except:
                    pass

        return interpretation

    def _apply_llm_interpretation(self, context: PlaylistContext, interpretation: Dict):
        """Apply LLM interpretation to context"""
        # Set mood
        mood_map = {
            "calm": MoodType.CALM,
            "energetic": MoodType.ENERGETIC,
            "happy": MoodType.HAPPY,
            "melancholic": MoodType.MELANCHOLIC,
            "focused": MoodType.FOCUSED,
            "angry": MoodType.ANGRY,
            "romantic": MoodType.ROMANTIC,
            "uplifting": MoodType.UPLIFTING
        }

        if interpretation.get("mood") in mood_map:
            context.primary_mood = mood_map[interpretation["mood"]]

        # Set other attributes
        context.energy_level = interpretation.get("energy", 0.5)
        context.instrumental_preference = 1 - interpretation.get("vocal_preference", 0.5)
        context.tempo_preference = interpretation.get("tempo", "medium")
        context.genres = interpretation.get("genres", [])
        context.avoid_characteristics = interpretation.get("avoid", [])

        # Add note about LLM interpretation
        context.parsing_notes.append("Interpreted via LLM due to low embedding similarity")


# Test the parser
if __name__ == "__main__":
    # Set up paths
    context_db_path = Path("data/contexts/music_contexts.json")
    embeddings_path = Path("data/contexts/embeddings.pkl")

    # Initialize parser
    print("Initializing Semantic Context Parser...")
    parser = SemanticContextParser(
        context_db_path=context_db_path,
        embeddings_path=embeddings_path,
        similarity_threshold=0.6
    )

    # Test prompts
    test_prompts = [
        # Direct matches
        "late night coding",
        "morning workout gym",

        # Close matches
        "programming through the night with coffee",
        "exercise music for the gym",

        # Ambiguous (will use LLM)
        "music that sounds like sunshine breaking through clouds",
        "something to match my melting into the couch mood",

        # Complex
        "upbeat but not too energetic music for cooking Italian dinner",
        "songs for when you're happy but also a bit nostalgic"
    ]

    print("\n" + "=" * 60)
    print("🧪 Testing Semantic Parser")
    print("=" * 60)

    for prompt in test_prompts:
        context = parser.parse(prompt)

        print(f"Prompt: '{prompt}'")
        print(f"Primary Mood: {context.primary_mood}")
        print(f"Energy: {context.energy_level}")
        print(f"Genres: {', '.join(context.genres) if context.genres else 'Various'}")
        print(f"Vocal Preference: {context.instrumental_preference}")
        print(f"Confidence: {context.confidence_score:.2f}")
        print(f"Notes: {context.parsing_notes[0] if context.parsing_notes else 'None'}")
