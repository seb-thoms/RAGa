"""Central configuration and path constants for RAGa"""
from pathlib import Path
from enum import Enum
import os
from dotenv import load_dotenv

# Load environment variables from .env file
# This MUST happen before we try to access os.environ
load_dotenv()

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

    @classmethod
    def ensure_directories(cls):
        """Create all necessary directories if they don't exist"""
        directories = [
            cls.CONFIG_DIR,
            cls.DATA_DIR,
            cls.CONTEXTS_DIR,
            cls.CACHE_DIR,
            cls.GENERATED_PLAYLISTS_DIR,
            cls.LOG_DIR
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

        print(f"✅ Ensured all directories exist under {PROJECT_ROOT}")

    @classmethod
    def verify_paths(cls) -> dict:
        """Verify which paths exist"""
        path_status = {}

        # Check all class attributes that are Paths
        for name, value in cls.__dict__.items():
            if isinstance(value, Path) and not name.startswith('_'):
                path_status[name] = {
                    'path': str(value),
                    'exists': value.exists(),
                    'is_file': value.is_file() if value.exists() else False,
                    'is_dir': value.is_dir() if value.exists() else False
                }

        return path_status


class Config:
    """Application configuration constants"""

    # LLM Settings
    DEFAULT_LLM_MODEL = "llama3.2"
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
    CACHE_DB_PATH = Paths.DATA_DIR / "cache" / "spotify_cache.db"

    # API Settings (for future)
    API_HOST = "localhost"
    API_PORT = 8000

    # Ollama Settings
    OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    # Spotify Settings
    SPOTIFY_CLIENT_ID = os.environ.get("SPOTIFY_CLIENT_ID")
    SPOTIFY_CLIENT_SECRET = os.environ.get("SPOTIFY_CLIENT_SECRET")
    SPOTIFY_REDIRECT_URI = os.environ.get("SPOTIFY_REDIRECT_URI", "http://localhost:8888/callback")
    SPOTIFY_SCOPE = "playlist-modify-public playlist-modify-private playlist-read-private"

    # Spotify Search Settings
    SPOTIFY_SEARCH_LIMIT = 10  # Results per search
    SPOTIFY_MAX_RETRIES = 3
    SPOTIFY_CACHE_DAYS = 30  # How long to cache track IDs

    @classmethod
    def verify_spotify_config(cls) -> bool:
        """Verify Spotify configuration is complete"""
        if not cls.SPOTIFY_CLIENT_ID or not cls.SPOTIFY_CLIENT_SECRET:
            print("❌ Spotify configuration missing!")
            print(f"   SPOTIFY_CLIENT_ID: {'✅' if cls.SPOTIFY_CLIENT_ID else '❌ Missing'}")
            print(f"   SPOTIFY_CLIENT_SECRET: {'✅' if cls.SPOTIFY_CLIENT_SECRET else '❌ Missing'}")
            print("\nMake sure your .env file contains:")
            print("SPOTIFY_CLIENT_ID=your_client_id")
            print("SPOTIFY_CLIENT_SECRET=your_client_secret")
            return False
        return True

    @classmethod
    def print_config(cls):
        """Print current configuration (hiding secrets)"""
        print("🔧 Current Configuration:")
        print(f"   Ollama Host: {cls.OLLAMA_HOST}")
        print(f"   Spotify Client ID: {'***' + cls.SPOTIFY_CLIENT_ID[-4:] if cls.SPOTIFY_CLIENT_ID else 'Not set'}")
        print(f"   Spotify Secret: {'***' if cls.SPOTIFY_CLIENT_SECRET else 'Not set'}")
        print(f"   Cache DB: {cls.CACHE_DB_PATH}")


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
