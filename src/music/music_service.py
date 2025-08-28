"""Music service integration layer for RAGa"""
from typing import Optional, List, Dict, Tuple
from abc import ABC, abstractmethod

from src.core.models import Playlist, Song
from src.music.spotify_client import SpotifyClient
from src.music.spotify_cache import SpotifyCache


class MusicService(ABC):
    """Abstract base class for music services"""

    @abstractmethod
    def search_track(self, song: Song) -> Optional[Dict]:
        """Search for a track and return track info"""
        pass

    @abstractmethod
    def create_playlist(self, playlist: Playlist) -> Optional[str]:
        """Create a playlist and return its URL"""
        pass

    @abstractmethod
    def enrich_playlist(self, playlist: Playlist) -> Tuple[Playlist, Dict]:
        """Enrich playlist with service-specific data"""
        pass


class SpotifyService(MusicService):
    """Spotify implementation of music service"""

    def __init__(self, client: Optional[SpotifyClient] = None):
        self.client = client or SpotifyClient()

    def search_track(self, song: Song) -> Optional[Dict]:
        """Search for a track on Spotify"""
        return self.client.search_track(song.title, song.artist)

    def create_playlist(self, playlist: Playlist) -> Optional[str]:
        """Create Spotify playlist and return URL"""
        # Search for all tracks and create playlist
        url, track_infos = self.client.search_and_create_playlist(playlist)
        return url

    def enrich_playlist(self, playlist: Playlist) -> Tuple[Playlist, Dict]:
        """Enrich playlist with Spotify data"""
        print(f"\n🎵 Enriching playlist with Spotify data...")

        results = {
            'found_tracks': [],
            'not_found': [],
            'total': len(playlist.songs),
            'spotify_url': None
        }

        # Search for each song
        for song in playlist.songs:
            track_info = self.search_track(song)

            if track_info:
                # Enrich song with Spotify data
                song.spotify_id = track_info['track_id']
                song.album = track_info.get('album_name')
                # Could add more data here (audio features, etc.)

                results['found_tracks'].append({
                    'song': song,
                    'spotify_info': track_info
                })
            else:
                results['not_found'].append(song)

        # Create the playlist
        results['spotify_url'] = self.create_playlist(playlist)

        return playlist, results

    def close(self):
        """Clean up resources"""
        self.client.close()


class MusicServiceFactory:
    """Factory for creating music service instances"""

    @staticmethod
    def create(service_type: str = "spotify") -> MusicService:
        """Create a music service instance"""
        service_type = service_type.lower()

        if service_type == "spotify":
            return SpotifyService()
        else:
            raise ValueError(f"Unknown service type: {service_type}")

    @staticmethod
    def available_services() -> List[str]:
        """List available music services"""
        return ["spotify"]  # Add more as we implement them
