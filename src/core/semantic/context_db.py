"""Context database for semantic understanding of music requests"""
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@dataclass
class MusicContext:
    """Represents a music context with all its attributes"""
    canonical_phrase: str
    embedding: Optional[np.ndarray] = None  # Will be computed
    energy: float = 0.5
    focus: float = 0.5
    social: float = 0.5
    vocal_preference: float = 0.5  # 0=instrumental, 1=vocal
    tempo: str = "medium"  # slow, medium, fast

    # Mood vector - multiple moods can coexist
    mood_calm: float = 0.0
    mood_energetic: float = 0.0
    mood_happy: float = 0.0
    mood_melancholic: float = 0.0
    mood_focused: float = 0.0
    mood_angry: float = 0.0
    mood_romantic: float = 0.0
    mood_uplifting: float = 0.0
    mood_confident: float = 0.0
    mood_nostalgic: float = 0.0

    # Music preferences
    typical_genres: List[str] = None
    avoid_characteristics: List[str] = None

    def __post_init__(self):
        if self.typical_genres is None:
            self.typical_genres = []
        if self.avoid_characteristics is None:
            self.avoid_characteristics = []

    def get_mood_vector(self) -> Dict[str, float]:
        """Get mood as a dictionary"""
        return {
            "calm": self.mood_calm,
            "energetic": self.mood_energetic,
            "happy": self.mood_happy,
            "melancholic": self.mood_melancholic,
            "focused": self.mood_focused,
            "angry": self.mood_angry,
            "romantic": self.mood_romantic,
            "uplifting": self.mood_uplifting
        }

    def to_dict(self) -> Dict:
        """Convert to dictionary, excluding embedding"""
        data = asdict(self)
        data.pop('embedding', None)
        return data


# Define our 100 contexts
MUSIC_CONTEXTS = [
    # === BASIC MOODS (20) ===
    MusicContext(
        canonical_phrase="happy upbeat music",
        energy=0.8, mood_happy=0.9, mood_uplifting=0.7,
        tempo="fast", vocal_preference=0.7,
        typical_genres=["pop", "dance", "funk"],
        avoid_characteristics=["sad", "slow", "melancholic"]
    ),
    MusicContext(
        canonical_phrase="deeply sad music",
        energy=0.2, mood_melancholic=0.9, mood_calm=0.6,
        tempo="slow", vocal_preference=0.8,
        typical_genres=["indie", "acoustic", "blues"],
        avoid_characteristics=["upbeat", "party"]
    ),
    MusicContext(
        canonical_phrase="calm relaxing music",
        energy=0.2, mood_calm=0.9, mood_happy=0.4,
        tempo="slow", vocal_preference=0.3,
        typical_genres=["ambient", "classical", "new age"],
        avoid_characteristics=["loud", "aggressive"]
    ),
    MusicContext(
        canonical_phrase="intensely focused concentration",
        energy=0.4, mood_focused=0.9, mood_calm=0.7,
        tempo="medium", vocal_preference=0.1,
        typical_genres=["classical", "ambient", "lo-fi"],
        avoid_characteristics=["distracting vocals", "sudden changes"]
    ),
    MusicContext(
        canonical_phrase="angry aggressive music",
        energy=0.9, mood_angry=0.9, mood_energetic=0.8,
        tempo="fast", vocal_preference=0.9,
        typical_genres=["metal", "punk", "hard rock"],
        avoid_characteristics=["soft", "mellow"]
    ),

    # === ACTIVITIES (25) ===
    MusicContext(
        canonical_phrase="late night coding",
        energy=0.3, mood_focused=0.9, mood_calm=0.7,
        social=0.0, tempo="medium", vocal_preference=0.2,
        typical_genres=["lo-fi", "ambient", "minimal techno"],
        avoid_characteristics=["distracting", "vocal-heavy", "aggressive"]
    ),
    MusicContext(
        canonical_phrase="morning workout gym",
        energy=0.9, mood_energetic=0.9, mood_uplifting=0.7,
        tempo="fast", vocal_preference=0.6,
        typical_genres=["hip-hop", "electronic", "rock"],
        avoid_characteristics=["slow", "sad", "quiet"]
    ),
    MusicContext(
        canonical_phrase="studying for exams",
        energy=0.3, mood_focused=0.9, mood_calm=0.8,
        social=0.0, tempo="slow", vocal_preference=0.1,
        typical_genres=["classical", "lo-fi", "piano"],
        avoid_characteristics=["lyrics", "loud", "party"]
    ),
    MusicContext(
        canonical_phrase="dinner party with friends",
        energy=0.6, mood_happy=0.7, social=0.9,
        tempo="medium", vocal_preference=0.5,
        typical_genres=["jazz", "soul", "acoustic"],
        avoid_characteristics=["aggressive", "too loud", "explicit"]
    ),
    MusicContext(
        canonical_phrase="cooking in the kitchen",
        energy=0.6, mood_happy=0.7, mood_uplifting=0.6,
        tempo="medium", vocal_preference=0.7,
        typical_genres=["soul", "funk", "world music"],
        avoid_characteristics=["heavy", "sad"]
    ),
    MusicContext(
        canonical_phrase="long road trip driving",
        energy=0.7, mood_uplifting=0.6, social=0.5,
        tempo="medium", vocal_preference=0.8,
        typical_genres=["rock", "indie", "country"],
        avoid_characteristics=["sleep-inducing", "too mellow"]
    ),
    MusicContext(
        canonical_phrase="yoga meditation session",
        energy=0.1, mood_calm=0.9, mood_focused=0.7,
        tempo="slow", vocal_preference=0.1,
        typical_genres=["ambient", "world", "new age"],
        avoid_characteristics=["loud", "fast", "vocals"]
    ),
    MusicContext(
        canonical_phrase="cleaning house chores",
        energy=0.7, mood_uplifting=0.7, mood_happy=0.6,
        tempo="fast", vocal_preference=0.8,
        typical_genres=["pop", "dance", "80s"],
        avoid_characteristics=["slow", "depressing"]
    ),
    MusicContext(
        canonical_phrase="reading a book quietly",
        energy=0.2, mood_calm=0.9, mood_focused=0.6,
        social=0.0, tempo="slow", vocal_preference=0.0,
        typical_genres=["classical", "piano", "ambient"],
        avoid_characteristics=["vocals", "distracting", "upbeat"]
    ),

    # === TIME-BASED (15) ===
    MusicContext(
        canonical_phrase="early morning sunrise",
        energy=0.4, mood_calm=0.7, mood_uplifting=0.6,
        tempo="slow", vocal_preference=0.3,
        typical_genres=["acoustic", "folk", "classical"],
        avoid_characteristics=["aggressive", "dark"]
    ),
    MusicContext(
        canonical_phrase="friday night party",
        energy=0.9, mood_happy=0.9, mood_energetic=0.9,
        social=1.0, tempo="fast", vocal_preference=0.8,
        typical_genres=["dance", "pop", "hip-hop"],
        avoid_characteristics=["slow", "sad", "mellow"]
    ),
    MusicContext(
        canonical_phrase="sunday afternoon relaxation",
        energy=0.3, mood_calm=0.8, mood_happy=0.5,
        tempo="slow", vocal_preference=0.5,
        typical_genres=["jazz", "soul", "acoustic"],
        avoid_characteristics=["stressful", "intense"]
    ),
    MusicContext(
        canonical_phrase="late night contemplation",
        energy=0.2, mood_melancholic=0.6, mood_calm=0.7,
        tempo="slow", vocal_preference=0.4,
        typical_genres=["indie", "alternative", "ambient"],
        avoid_characteristics=["upbeat", "party"]
    ),

    # === EMOTIONAL JOURNEYS (15) ===
    MusicContext(
        canonical_phrase="getting over breakup",
        energy=0.3, mood_melancholic=0.8, mood_uplifting=0.3,
        tempo="slow", vocal_preference=0.9,
        typical_genres=["indie", "soul", "alternative"],
        avoid_characteristics=["romantic", "love songs"]
    ),
    MusicContext(
        canonical_phrase="celebrating success achievement",
        energy=0.8, mood_happy=0.9, mood_confident=0.8,
        tempo="fast", vocal_preference=0.7,
        typical_genres=["pop", "hip-hop", "rock"],
        avoid_characteristics=["sad", "mellow"]
    ),
    MusicContext(
        canonical_phrase="feeling nostalgic memories",
        energy=0.4, mood_melancholic=0.6, mood_happy=0.4,
        tempo="medium", vocal_preference=0.8,
        typical_genres=["classic rock", "80s", "90s"],
        avoid_characteristics=["modern", "electronic"]
    ),
    MusicContext(
        canonical_phrase="finding inner peace",
        energy=0.2, mood_calm=0.9, mood_uplifting=0.5,
        tempo="slow", vocal_preference=0.2,
        typical_genres=["ambient", "meditation", "world"],
        avoid_characteristics=["chaotic", "loud"]
    ),

    # === ENVIRONMENTAL (15) ===
    MusicContext(
        canonical_phrase="rainy day indoors",
        energy=0.3, mood_calm=0.7, mood_melancholic=0.5,
        tempo="slow", vocal_preference=0.6,
        typical_genres=["jazz", "indie", "acoustic"],
        avoid_characteristics=["upbeat", "party"]
    ),
    MusicContext(
        canonical_phrase="summer beach vibes",
        energy=0.7, mood_happy=0.8, mood_uplifting=0.7,
        tempo="medium", vocal_preference=0.7,
        typical_genres=["reggae", "tropical house", "pop"],
        avoid_characteristics=["dark", "heavy"]
    ),
    MusicContext(
        canonical_phrase="cozy winter fireplace",
        energy=0.2, mood_calm=0.8, mood_romantic=0.5,
        tempo="slow", vocal_preference=0.5,
        typical_genres=["folk", "acoustic", "jazz"],
        avoid_characteristics=["cold", "electronic"]
    ),
    MusicContext(
        canonical_phrase="city walking urban",
        energy=0.6, mood_energetic=0.6, mood_focused=0.5,
        tempo="medium", vocal_preference=0.6,
        typical_genres=["hip-hop", "electronic", "indie"],
        avoid_characteristics=["country", "slow"]
    ),

    # === CULTURAL/SPECIAL (10) ===
    MusicContext(
        canonical_phrase="diwali celebration festival",
        energy=0.8, mood_happy=0.9, mood_uplifting=0.8,
        social=1.0, tempo="fast", vocal_preference=0.8,
        typical_genres=["bollywood", "bhangra", "world"],
        avoid_characteristics=["sad", "western classical"]
    ),
    MusicContext(
        canonical_phrase="christmas holiday morning",
        energy=0.5, mood_happy=0.8, mood_calm=0.6,
        social=0.8, tempo="medium", vocal_preference=0.9,
        typical_genres=["holiday", "classical", "jazz"],
        avoid_characteristics=["dark", "aggressive"]
    ),

    # Add more contexts to reach 100...
]


class ContextDatabase:
    """Manages the context database and similarity searches"""

    def __init__(self, contexts: List[MusicContext] = None):
        self.contexts = contexts or MUSIC_CONTEXTS
        self.embeddings = None
        self.embedding_model = None

    def save_to_file(self, filepath: Path):
        """Save contexts to JSON file"""
        data = {
            "contexts": [ctx.to_dict() for ctx in self.contexts]
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load_from_file(self, filepath: Path):
        """Load contexts from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)

        self.contexts = []
        for ctx_data in data["contexts"]:
            # Remove any None values from lists
            if ctx_data.get("typical_genres") is None:
                ctx_data["typical_genres"] = []
            if ctx_data.get("avoid_characteristics") is None:
                ctx_data["avoid_characteristics"] = []
            self.contexts.append(MusicContext(**ctx_data))

    def get_context_by_phrase(self, phrase: str) -> Optional[MusicContext]:
        """Get a specific context by its canonical phrase"""
        for ctx in self.contexts:
            if ctx.canonical_phrase.lower() == phrase.lower():
                return ctx
        return None

    def get_all_contexts(self) -> List[MusicContext]:
        """Get all contexts"""
        return self.contexts


# Create and save the initial database
if __name__ == "__main__":
    db = ContextDatabase()

    # Save to file
    db_path = Path("data/contexts/music_contexts.json")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db.save_to_file(db_path)

    print(f"Created context database with {len(db.contexts)} contexts")
    print(f"Saved to: {db_path}")

    # Show some examples
    print("\nSample contexts:")
    for i, ctx in enumerate(db.contexts[:5]):
        print(f"\n{i + 1}. {ctx.canonical_phrase}")
        print(f"   Energy: {ctx.energy}, Tempo: {ctx.tempo}")
        print(f"   Genres: {', '.join(ctx.typical_genres)}")
