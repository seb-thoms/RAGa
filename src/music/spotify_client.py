"""Spotify API client for RAGa"""
import os
import re
import time
import webbrowser
from typing import List, Dict, Optional, Tuple
from urllib.parse import quote

import spotipy
from spotipy.oauth2 import SpotifyOAuth
from spotipy.exceptions import SpotifyException

from src.core.models import Song, Playlist
from src.music.spotify_cache import SpotifyCache
from src.config import Config


class SpotifyClient:
    """Handles all Spotify API interactions"""

    def __init__(self, cache: Optional[SpotifyCache] = None):
        """Initialize Spotify client with authentication"""

        # Check for credentials
        if not Config.SPOTIFY_CLIENT_ID or not Config.SPOTIFY_CLIENT_SECRET:
            raise ValueError(
                "Missing Spotify credentials. Please set SPOTIFY_CLIENT_ID and "
                "SPOTIFY_CLIENT_SECRET in your .env file"
            )

        # Initialize cache
        self.cache = cache or SpotifyCache()

        # Set up authentication
        self.auth_manager = SpotifyOAuth(
            client_id=Config.SPOTIFY_CLIENT_ID,
            client_secret=Config.SPOTIFY_CLIENT_SECRET,
            redirect_uri=Config.SPOTIFY_REDIRECT_URI,
            scope=Config.SPOTIFY_SCOPE,
            cache_path=".spotify_cache"
        )

        # Initialize client
        self.sp = spotipy.Spotify(auth_manager=self.auth_manager)

        # Test connection
        try:
            self.current_user = self.sp.current_user()
            print(f"Connected to Spotify as: {self.current_user['display_name']}")
        except Exception as e:
            print(f"Spotify connection failed: {e}")
            raise

        # Track statistics
        self.stats = {
            'searches': 0,
            'cache_hits': 0,
            'not_found': 0,
            'api_calls': 0
        }

    def search_track(
            self,
            song_title: str,
            artist_name: str,
            use_cache: bool = True
    ) -> Optional[Dict]:
        """Search for a track on Spotify

        Returns track info dict or None if not found
        """
        self.stats['searches'] += 1

        # Check cache first
        if use_cache:
            cached = self.cache.get(song_title, artist_name)
            if cached:
                self.stats['cache_hits'] += 1
                print(f" Cache hit: {song_title} - {artist_name}")
                return cached

        # Search strategies in order of preference
        search_strategies = [
            # 1. Exact match with both title and artist
            f'track:"{song_title}" artist:"{artist_name}"',

            # 2. Looser match
            f'{song_title} {artist_name}',

            # 3. Normalized search (remove special characters)
            f'{self._normalize_text(song_title)} {self._normalize_text(artist_name)}',

            # 4. Just the song title
            f'track:"{song_title}"'
        ]

        for strategy in search_strategies:
            try:
                self.stats['api_calls'] += 1
                results = self.sp.search(
                    q=strategy,
                    type='track',
                    limit=Config.SPOTIFY_SEARCH_LIMIT
                )

                if results['tracks']['items']:
                    # Find best match
                    track = self._find_best_match(
                        results['tracks']['items'],
                        song_title,
                        artist_name
                    )

                    if track:
                        # Cache the result
                        if use_cache:
                            self.cache.set(song_title, artist_name, track)

                        print(f"Found: {track['name']} - {', '.join([a['name'] for a in track['artists']])}")
                        return self._extract_track_info(track)

            except SpotifyException as e:
                if e.http_status == 429:  # Rate limited
                    retry_after = int(e.headers.get('Retry-After', 5))
                    print(f"Rate limited. Waiting {retry_after}s...")
                    time.sleep(retry_after)
                else:
                    print(f"Spotify API error: {e}")

            except Exception as e:
                print(f"Search error: {e}")

        # Not found
        self.stats['not_found'] += 1
        print(f"Not found: {song_title} - {artist_name}")
        return None

    def _normalize_text(self, text: str) -> str:
        """Normalize text for searching"""
        # Remove special characters but keep spaces
        text = re.sub(r'[^\w\s]', '', text)

        # Handle common variations
        text = text.replace(' feat ', ' ')
        text = text.replace(' ft ', ' ')
        text = text.replace(' featuring ', ' ')
        text = text.replace(' and ', ' & ')

        return text.strip()

    def _find_best_match(
            self,
            tracks: List[Dict],
            target_title: str,
            target_artist: str
    ) -> Optional[Dict]:
        """Find the best matching track from search results"""

        # Normalize targets
        target_title_norm = self._normalize_text(target_title.lower())
        target_artist_norm = self._normalize_text(target_artist.lower())

        best_match = None
        best_score = 0

        for track in tracks:
            # Get track details
            track_title = track['name']
            track_artists = ', '.join([a['name'] for a in track['artists']])

            # Normalize
            track_title_norm = self._normalize_text(track_title.lower())
            track_artists_norm = self._normalize_text(track_artists.lower())

            # Calculate match score
            title_score = self._similarity_score(target_title_norm, track_title_norm)
            artist_score = self._similarity_score(target_artist_norm, track_artists_norm)

            # Weight title match more heavily
            total_score = (title_score * 0.7) + (artist_score * 0.3)

            # Bonus for popularity (slight preference for more popular tracks)
            popularity_bonus = track.get('popularity', 0) / 1000  # Small bonus
            total_score += popularity_bonus

            if total_score > best_score:
                best_score = total_score
                best_match = track

        # Require minimum match score
        if best_score < 0.5:
            return None

        return best_match

    def _similarity_score(self, s1: str, s2: str) -> float:
        """Calculate similarity between two strings (0-1)"""
        # Simple approach - could use more sophisticated methods
        if s1 == s2:
            return 1.0

        # Check if one contains the other
        if s1 in s2 or s2 in s1:
            return 0.8

        # Token overlap
        tokens1 = set(s1.split())
        tokens2 = set(s2.split())

        if not tokens1 or not tokens2:
            return 0.0

        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)

        return len(intersection) / len(union)

    def _extract_track_info(self, track: Dict) -> Dict:
        """Extract relevant info from Spotify track object"""
        return {
            'track_id': track['id'],
            'track_name': track['name'],
            'artist_name': ', '.join([a['name'] for a in track['artists']]),
            'album_name': track['album']['name'],
            'track_uri': track['uri'],
            'popularity': track.get('popularity', 0),
            'preview_url': track.get('preview_url')
        }

    def create_playlist(
            self,
            playlist: Playlist,
            track_infos: List[Dict],
            public: bool = True
    ) -> Optional[str]:
        """Create a Spotify playlist and return its URL"""

        try:
            # Create playlist
            sp_playlist = self.sp.user_playlist_create(
                user=self.current_user['id'],
                name=playlist.title[:100],  # Spotify limit
                public=public,
                description=f"{playlist.description[:300]}... (Generated by RAGa)"
            )

            # Get track URIs
            track_uris = [
                info['track_uri'] for info in track_infos
                if info and 'track_uri' in info
            ]

            if track_uris:
                # Add tracks to playlist (Spotify limits to 100 at a time)
                for i in range(0, len(track_uris), 100):
                    batch = track_uris[i:i + 100]
                    self.sp.playlist_add_items(sp_playlist['id'], batch)

                print(f"Created Spotify playlist: {sp_playlist['name']}")
                print(f"Added {len(track_uris)} tracks")
                print(f"URL: {sp_playlist['external_urls']['spotify']}")

                return sp_playlist['external_urls']['spotify']
            else:
                print("No valid tracks to add to playlist")
                return None

        except Exception as e:
            print(f"Error creating playlist: {e}")
            return None

    def search_and_create_playlist(
            self,
            playlist: Playlist,
            show_progress: bool = True
    ) -> Tuple[Optional[str], List[Dict]]:
        """Search for all songs and create Spotify playlist

        Returns (playlist_url, track_infos)
        """
        print(f"Searching for {len(playlist.songs)} songs on Spotify...")

        track_infos = []
        not_found = []

        for i, song in enumerate(playlist.songs, 1):
            if show_progress:
                print(f"\n[{i}/{len(playlist.songs)}] Searching: {song.title} - {song.artist}")

            # Search for track
            track_info = self.search_track(song.title, song.artist)

            if track_info:
                track_infos.append(track_info)
                # Update song with Spotify ID
                song.spotify_id = track_info['track_id']
            else:
                not_found.append(f"{song.title} - {song.artist}")
                track_infos.append(None)  # Maintain order

        # Print summary
        found_count = len([t for t in track_infos if t])
        print(f"Search Summary:")
        print(f"Found: {found_count}/{len(playlist.songs)} songs")
        print(f"Cache hits: {self.stats['cache_hits']}/{self.stats['searches']}")
        print(f"API calls: {self.stats['api_calls']}")

        if not_found:
            print(f"Not found on Spotify ({len(not_found)} songs):")
            for song in not_found[:5]:  # Show first 5
                print(f"  - {song}")
            if len(not_found) > 5:
                print(f"  ... and {len(not_found) - 5} more")

        # Create playlist if we have tracks
        playlist_url = None
        if found_count > 0:
            # Filter out None values for playlist creation
            valid_tracks = [t for t in track_infos if t]
            playlist_url = self.create_playlist(playlist, valid_tracks)
        else:
            print("No tracks found - cannot create playlist")

        return playlist_url, track_infos

    def get_audio_features(self, track_ids: List[str]) -> Dict[str, Dict]:
        """Get audio features for tracks (for future use)"""
        features = {}

        # Spotify allows max 100 tracks per request
        for i in range(0, len(track_ids), 100):
            batch = track_ids[i:i + 100]
            try:
                batch_features = self.sp.audio_features(batch)
                for track_id, feat in zip(batch, batch_features):
                    if feat:
                        features[track_id] = feat
            except Exception as e:
                print(f"Error getting audio features: {e}")

        return features

    def close(self):
        """Close connections"""
        self.cache.close()


# Test the client
if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    print("Testing Spotify Client...")

    try:
        client = SpotifyClient()

        # Test search
        test_songs = [
            ("Bohemian Rhapsody", "Queen"),
            ("Hotel California", "Eagles"),
            ("Imagine", "John Lennon"),
            ("Shape of You", "Ed Sheeran"),
            ("Fake Song Name", "Fake Artist")  # Should not be found
        ]

        print("\n🔍 Testing track search:")
        for title, artist in test_songs:
            result = client.search_track(title, artist)
            if result:
                print(f"{title} - {artist}: {result['track_uri']}")
            else:
                print(f"{title} - {artist}: Not found")

        # Show cache stats
        print(f" Cache stats: {client.cache.get_stats()}")

        client.close()

    except Exception as e:
        print(f" Error: {e}")
