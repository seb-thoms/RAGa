"""Data models for RAGa playlist generation"""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, validator
from enum import Enum
from datetime import datetime


class MoodType(str, Enum):
    """Common mood categories in music"""
    HAPPY = "happy"
    SAD = "sad"
    ENERGETIC = "energetic"
    CALM = "calm"
    NOSTALGIC = "nostalgic"
    FOCUSED = "focused"
    ROMANTIC = "romantic"
    ANGRY = "angry"
    MELANCHOLIC = "melancholic"
    UPLIFTING = "uplifting"
    DARK = "dark"
    DREAMY = "dreamy"
    CONFIDENT = "confident"
    PEACEFUL = "peaceful"


class ActivityType(str, Enum):
    """Common activities for music contexts"""
    WORKING = "working"
    STUDYING = "studying"
    EXERCISING = "exercising"
    RELAXING = "relaxing"
    PARTYING = "partying"
    DRIVING = "driving"
    COOKING = "cooking"
    READING = "reading"
    SLEEPING = "sleeping"
    SOCIALIZING = "socializing"
    CLEANING = "cleaning"
    GAMING = "gaming"
    MEDITATING = "meditating"


class TimeContext(str, Enum):
    """Time-based contexts"""
    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"
    LATE_NIGHT = "late_night"
    DAWN = "dawn"
    RUSH_HOUR = "rush_hour"
    WEEKEND = "weekend"


class PlaylistContext(BaseModel):
    """Parsed context from user prompt"""
    # Primary attributes
    primary_mood: Optional[MoodType] = None
    secondary_mood: Optional[MoodType] = None
    activity: Optional[ActivityType] = None
    time_context: Optional[TimeContext] = None

    # Music preferences
    genres: List[str] = Field(default_factory=list)
    exclude_genres: List[str] = Field(default_factory=list)
    specific_artists: List[str] = Field(default_factory=list)
    reference_artists: List[str] = Field(default_factory=list)  # "like X"
    exclude_artists: List[str] = Field(default_factory=list)

    # Musical characteristics (0-1 scale)
    energy_level: Optional[float] = Field(None, ge=0, le=1)
    tempo_preference: Optional[str] = None  # "slow", "medium", "fast"
    instrumental_preference: Optional[float] = Field(None, ge=0, le=1)  # 0=vocals ok, 1=instrumental only

    # Time and era
    era: Optional[str] = None  # "90s", "2000s", "current"
    duration_minutes: Optional[int] = Field(None, ge=10, le=480)  # playlist duration

    # Special attributes
    cultural_context: Optional[str] = None
    weather_context: Optional[str] = None
    social_context: Optional[bool] = None  # alone vs with others

    # Avoid characteristics
    avoid_explicit: bool = False
    avoid_characteristics: List[str] = Field(default_factory=list)

    # Metadata
    original_prompt: str
    confidence_score: float = Field(default=1.0, ge=0, le=1)
    parsing_notes: List[str] = Field(default_factory=list)
    ambiguous_elements: List[str] = Field(default_factory=list)

    @validator('energy_level', 'instrumental_preference')
    def round_floats(cls, v):
        """Round float values to 2 decimal places"""
        if v is not None:
            return round(v, 2)
        return v

    def to_prompt_variables(self) -> Dict[str, Any]:
        """Convert context to variables for prompt templates"""
        return {
            "mood": f"{self.primary_mood.value if self.primary_mood else 'varied'}",
            "activity": self.activity.value if self.activity else "general listening",
            "energy": self._energy_description(),
            "genres": ", ".join(self.genres) if self.genres else "various genres",
            "constraints": self._build_constraints(),
            "special_notes": " ".join(self.parsing_notes)
        }

    def _energy_description(self) -> str:
        """Convert energy level to descriptive text"""
        if self.energy_level is None:
            return "moderate energy"
        elif self.energy_level < 0.3:
            return "low energy, calm"
        elif self.energy_level < 0.7:
            return "medium energy"
        else:
            return "high energy, upbeat"

    def _build_constraints(self) -> str:
        """Build constraint description for prompts"""
        constraints = []
        if self.exclude_genres:
            constraints.append(f"avoid {', '.join(self.exclude_genres)}")
        if self.avoid_explicit:
            constraints.append("keep it clean, no explicit content")
        if self.instrumental_preference and self.instrumental_preference > 0.7:
            constraints.append("prefer instrumental tracks")
        if self.avoid_characteristics:
            constraints.append(f"avoid {', '.join(self.avoid_characteristics)}")
        return "; ".join(constraints) if constraints else "no specific constraints"


class Song(BaseModel):
    """Individual song in a playlist"""
    title: str
    artist: str
    album: Optional[str] = None
    year: Optional[int] = None
    genre: Optional[str] = None

    # Spotify integration
    spotify_id: Optional[str] = None
    spotify_uri: Optional[str] = None
    preview_url: Optional[str] = None
    audio_features: Optional[Dict[str, float]] = None

    # Context for why this song was chosen
    explanation: Optional[str] = None
    energy_match: Optional[float] = None
    mood_match: Optional[float] = None


class Playlist(BaseModel):
    """Generated playlist with metadata"""
    id: str
    title: str
    description: str
    songs: List[Song]
    context: PlaylistContext

    # Generation metadata
    created_at: datetime = Field(default_factory=datetime.now)
    generation_time_ms: Optional[int] = None
    model_used: Optional[str] = None
    total_cost: Optional[float] = None

    # Music service integration
    spotify_url: Optional[str] = None
    apple_music_url: Optional[str] = None

    # Quality metrics
    coherence_score: Optional[float] = None
    diversity_score: Optional[float] = None
    user_rating: Optional[float] = None
