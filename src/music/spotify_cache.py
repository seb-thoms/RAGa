"""Cache layer for Spotify searches to minimize API calls"""
import json
import sqlite3
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
from pathlib import Path
import hashlib

from sqlalchemy import create_engine, Column, String, DateTime, Integer, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

from src.config import Config, Paths

Base = declarative_base()


class SpotifyTrackCache(Base):
    """Cache entry for Spotify track searches"""
    __tablename__ = 'track_cache'

    id = Column(Integer, primary_key=True)
    search_key = Column(String(255), unique=True, index=True)  # Hash of search query
    query = Column(Text)  # Original query for debugging
    track_id = Column(String(50))  # Spotify track ID
    track_name = Column(String(255))
    artist_name = Column(String(255))
    album_name = Column(String(255))
    track_uri = Column(String(100))  # spotify:track:xxx
    popularity = Column(Integer)
    preview_url = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    def is_expired(self) -> bool:
        """Check if cache entry is expired"""
        expiry_time = self.created_at + timedelta(days=Config.SPOTIFY_CACHE_DAYS)
        return datetime.utcnow() > expiry_time

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'track_id': self.track_id,
            'track_name': self.track_name,
            'artist_name': self.artist_name,
            'album_name': self.album_name,
            'track_uri': self.track_uri,
            'popularity': self.popularity,
            'preview_url': self.preview_url
        }


class SpotifyCache:
    """Manages the Spotify search cache"""

    def __init__(self, db_path: Optional[Path] = None):
        """Initialize cache with database"""
        if db_path is None:
            db_path = Config.CACHE_DB_PATH

        # Ensure directory exists
        db_path.parent.mkdir(parents=True, exist_ok=True)

        # Create engine and session
        self.engine = create_engine(f'sqlite:///{db_path}')
        Base.metadata.create_all(self.engine)

        SessionLocal = sessionmaker(bind=self.engine)
        self.session: Session = SessionLocal()

        print(f"Spotify cache initialized at: {db_path}")

    def _generate_search_key(self, song_title: str, artist_name: str) -> str:
        """Generate a unique key for the search query"""
        # Normalize the query
        normalized = f"{song_title.lower().strip()}|{artist_name.lower().strip()}"
        # Create hash for consistent key
        return hashlib.md5(normalized.encode()).hexdigest()

    def get(self, song_title: str, artist_name: str) -> Optional[Dict]:
        """Get cached track info if exists and not expired"""
        search_key = self._generate_search_key(song_title, artist_name)

        try:
            cache_entry = self.session.query(SpotifyTrackCache).filter_by(
                search_key=search_key
            ).first()

            if cache_entry:
                if cache_entry.is_expired():
                    # Delete expired entry
                    self.session.delete(cache_entry)
                    self.session.commit()
                    return None

                return cache_entry.to_dict()

            return None

        except Exception as e:
            print(f"Cache lookup error: {e}")
            return None

    def set(
            self,
            song_title: str,
            artist_name: str,
            track_info: Dict
    ):
        """Cache track information"""
        search_key = self._generate_search_key(song_title, artist_name)

        try:
            # Check if already exists
            existing = self.session.query(SpotifyTrackCache).filter_by(
                search_key=search_key
            ).first()

            if existing:
                # Update existing entry
                existing.track_id = track_info.get('id')
                existing.track_name = track_info.get('name')
                existing.artist_name = ', '.join(
                    [artist['name'] for artist in track_info.get('artists', [])]
                )
                existing.album_name = track_info.get('album', {}).get('name')
                existing.track_uri = track_info.get('uri')
                existing.popularity = track_info.get('popularity', 0)
                existing.preview_url = track_info.get('preview_url')
                existing.created_at = datetime.utcnow()
            else:
                # Create new entry
                cache_entry = SpotifyTrackCache(
                    search_key=search_key,
                    query=f"{song_title} - {artist_name}",
                    track_id=track_info.get('id'),
                    track_name=track_info.get('name'),
                    artist_name=', '.join(
                        [artist['name'] for artist in track_info.get('artists', [])]
                    ),
                    album_name=track_info.get('album', {}).get('name'),
                    track_uri=track_info.get('uri'),
                    popularity=track_info.get('popularity', 0),
                    preview_url=track_info.get('preview_url')
                )
                self.session.add(cache_entry)

            self.session.commit()

        except Exception as e:
            print(f"Cache write error: {e}")
            self.session.rollback()

    def get_stats(self) -> Dict:
        """Get cache statistics"""
        try:
            total_entries = self.session.query(SpotifyTrackCache).count()

            # Count expired entries
            expired_count = 0
            for entry in self.session.query(SpotifyTrackCache).all():
                if entry.is_expired():
                    expired_count += 1

            return {
                'total_entries': total_entries,
                'active_entries': total_entries - expired_count,
                'expired_entries': expired_count,
                'cache_hit_rate': 0.0  # TODO: Track this with usage
            }
        except:
            return {'error': 'Could not retrieve stats'}

    def clear_expired(self):
        """Remove all expired entries"""
        try:
            expired_count = 0
            for entry in self.session.query(SpotifyTrackCache).all():
                if entry.is_expired():
                    self.session.delete(entry)
                    expired_count += 1

            self.session.commit()
            print(f"🧹 Cleared {expired_count} expired cache entries")

        except Exception as e:
            print(f"Error clearing cache: {e}")
            self.session.rollback()

    def clear_all(self):
        """Clear entire cache"""
        try:
            count = self.session.query(SpotifyTrackCache).delete()
            self.session.commit()
            print(f"Cleared {count} cache entries")
        except Exception as e:
            print(f"Error clearing cache: {e}")
            self.session.rollback()

    def close(self):
        """Close database session"""
        self.session.close()


# Test the cache
if __name__ == "__main__":
    cache = SpotifyCache()

    # Test data
    test_track = {
        'id': '4iV5W9uYEdYUVa79Axb7Rh',
        'name': 'Bohemian Rhapsody',
        'artists': [{'name': 'Queen'}],
        'album': {'name': 'A Night at the Opera'},
        'uri': 'spotify:track:4iV5W9uYEdYUVa79Axb7Rh',
        'popularity': 82,
        'preview_url': 'https://example.com/preview'
    }

    # Test caching
    print("Testing Spotify cache...")

    # Cache a track
    cache.set("Bohemian Rhapsody", "Queen", test_track)
    print("Cached track")

    # Retrieve from cache
    result = cache.get("Bohemian Rhapsody", "Queen")
    if result:
        print(f"Retrieved from cache: {result['track_name']} - {result['artist_name']}")

    # Test with different capitalization
    result2 = cache.get("bohemian rhapsody", "queen")
    if result2:
        print("Case-insensitive retrieval works")

    # Stats
    stats = cache.get_stats()
    print(f"\nCache stats: {stats}")

    cache.close()
