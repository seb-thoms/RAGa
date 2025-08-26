"""Central configuration and path constants for RAGa"""
import os
from enum import Enum
from pathlib import Path

# Get project root - this file should be in src/config.py
_CURRENT_FILE = Path(__file__)
PROJECT_ROOT = _CURRENT_FILE.parent.parent  # Go up from src/config.py to project root

# Alternatively, use environment variable if set
PROJECT_ROOT = Path(os.environ.get('RAGA_ROOT', PROJECT_ROOT))


class Paths:
    """All project paths as constants"""

    # Project structure
    SRC_DIR = PROJECT_ROOT / "src"
    CONFIG_DIR = PROJECT_ROOT / "config"
    DATA_DIR = PROJECT_ROOT / "data"

    # Config files
    PROMPTS_YAML = CONFIG_DIR / "prompts.yaml"

    # Data directories
    CONTEXTS_DIR = DATA_DIR / "contexts"
    CACHE_DIR = DATA_DIR / "cache"
    GENERATED_PLAYLISTS_DIR = DATA_DIR / "generated_playlists"

    # Context database files
    MUSIC_CONTEXTS_JSON = CONTEXTS_DIR / "music_contexts.json"
    CONTEXT_EMBEDDINGS_PKL = CONTEXTS_DIR / "embeddings.pkl"

    # Log directory
    LOG_DIR = PROJECT_ROOT / "logs"
    LOG_FILE = LOG_DIR / "raga.log"


class Config:
    """Application configuration constants"""

    # LLM Settings
    DEFAULT_LLM_MODEL = "llama3"
    DEFAULT_TEMPERATURE = 0.7
    DEFAULT_MAX_TOKENS = 3000
    LLM_TIMEOUT = 60

    # Playlist Generation
    DEFAULT_NUM_SONGS = 20
    MIN_SONGS = 5
    MAX_SONGS = 50

    # Semantic Parser
    SIMILARITY_THRESHOLD = 0.6
    TOP_K_CONTEXTS = 3

    # Embedding Model
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM = 384

    # Cache Settings
    CACHE_ENABLED = True
    CACHE_TTL_SECONDS = 3600  # 1 hour

    # API Settings (for future)
    API_HOST = "localhost"
    API_PORT = 8000

    # Ollama Settings
    OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


class PromptTemplates(Enum):
    """Available prompt template types"""
    STANDARD = "standard_playlist"
    FOCUSED_WORK = "focused_work_playlist"
    EMOTIONAL_JOURNEY = "emotional_journey_playlist"
    DISCOVERY = "discovery_playlist"


class MusicGenres(Enum):
    """Standard music genres"""
    ROCK = "rock"
    POP = "pop"
    JAZZ = "jazz"
    CLASSICAL = "classical"
    HIPHOP = "hip-hop"
    ELECTRONIC = "electronic"
    COUNTRY = "country"
    RNB = "r&b"
    SOUL = "soul"
    FUNK = "funk"
    DISCO = "disco"
    PUNK = "punk"
    METAL = "metal"
    INDIE = "indie"
    FOLK = "folk"
    BLUES = "blues"
    REGGAE = "reggae"
    LATIN = "latin"
    WORLD = "world"
    LOFI = "lo-fi"
    AMBIENT = "ambient"

    @classmethod
    def get_all(cls) -> list:
        """Get all genre values as a list"""
        return [genre.value for genre in cls]
