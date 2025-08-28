"""Main playlist generator that orchestrates all components"""
import re
import json
import time
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import uuid

from src.core.models import Playlist, Song, PlaylistContext
from src.core.semantic.parser import SemanticContextParser
from src.llm.prompt_manager import PromptTemplateManager
from src.llm.ollama_client import OllamaClient
from src.config import Paths, Config
from src.music.music_service import MusicServiceFactory, MusicService


class PlaylistGenerator:
    """Orchestrates the entire playlist generation process"""

    def __init__(
            self,
            semantic_parser: Optional[SemanticContextParser] = None,
            prompt_manager: Optional[PromptTemplateManager] = None,
            llm_client: Optional[OllamaClient] = None,
            music_service: Optional[MusicService] = None
    ):
        """Initialize with components"""
        # Ensure directories exist
        Paths.ensure_directories()

        # Initialize components with defaults if not provided
        self.semantic_parser = semantic_parser or SemanticContextParser()
        self.prompt_manager = prompt_manager or PromptTemplateManager()
        self.llm_client = llm_client or OllamaClient()
        self.music_service = music_service  # Optional - only if user wants Spotify

        print("🎵 RAGa Playlist Generator initialized!")

    def generate(
            self,
            prompt: str,
            num_songs: int = None,
            temperature: float = None,
            create_spotify: bool = False
    ) -> Playlist:
        """Generate a playlist from natural language prompt"""
        # Use defaults from config
        num_songs = num_songs or Config.DEFAULT_NUM_SONGS
        temperature = temperature or Config.DEFAULT_TEMPERATURE

        print(f"\n{'=' * 60}")
        print(f"🎵 Generating playlist for: '{prompt}'")
        print(f"{'=' * 60}")

        start_time = time.time()

        # Step 1: Parse the context
        print("\n1️⃣  Parsing context...")
        context = self.semantic_parser.parse(prompt)
        self._print_context_summary(context)

        # Step 2: Generate optimized prompt
        print("\n2️⃣  Creating optimized prompt...")
        prompt_components = self.prompt_manager.generate_prompt(context, num_songs)
        print(f"   Template: {prompt_components.template_name}")
        print(f"   Confidence: {prompt_components.confidence_score:.2f}")

        # Step 3: Generate playlist with LLM
        print("\n3️⃣  Generating playlist with LLM...")
        llm_response = self._generate_with_llm(
            prompt_components,
            temperature
        )

        if not llm_response["success"]:
            raise Exception(f"LLM generation failed: {llm_response.get('error', 'Unknown error')}")

        # Step 4: Parse the response
        print("\n4️⃣  Parsing playlist...")
        playlist = self._parse_llm_response(
            llm_response["response"],
            context,
            generation_time=time.time() - start_time
        )

        print(f"\n✅ Generated {len(playlist.songs)} songs in {playlist.generation_time_ms / 1000:.1f}s")

        # Create Spotify playlist if requested
        if create_spotify and self.music_service:
            print("\n🎧 Creating Spotify playlist...")
            try:
                playlist, spotify_results = self.music_service.enrich_playlist(playlist)

                if spotify_results['spotify_url']:
                    print(f"\n🎉 Spotify playlist created!")
                    print(f"🔗 Listen here: {spotify_results['spotify_url']}")
                    playlist.spotify_url = spotify_results['spotify_url']

            except Exception as e:
                print(f"\n⚠️  Could not create Spotify playlist: {e}")
        elif create_spotify and not self.music_service:
            print("\n⚠️  Spotify integration not configured. Add credentials to .env file.")

        return playlist

    def _print_context_summary(self, context: PlaylistContext):
        """Print a summary of parsed context"""
        print(f"   Mood: {context.primary_mood or 'varied'}")
        print(f"   Energy: {context.energy_level or 'moderate'}")
        print(f"   Activity: {context.activity or 'general'}")
        print(f"   Genres: {', '.join(context.genres) if context.genres else 'varied'}")
        if context.avoid_characteristics:
            print(f"   Avoid: {', '.join(context.avoid_characteristics)}")

    def _generate_with_llm(
            self,
            prompt_components,
            temperature: float
    ) -> Dict:
        """Generate playlist using LLM"""
        # Combine system and main prompts
        full_prompt = f"{prompt_components.system_prompt}\n\n{prompt_components.main_prompt}"

        # Generate with retries
        max_retries = 3
        for attempt in range(max_retries):
            result = self.llm_client.generate(
                prompt=full_prompt,
                temperature=temperature,
                max_tokens=3000  # Enough for 20 songs with explanations
            )

            if result["success"]:
                return result

            print(f"   ⚠️  Attempt {attempt + 1} failed: {result.get('error', 'Unknown')}")
            if attempt < max_retries - 1:
                print(f"   🔄 Retrying...")
                time.sleep(2)

        return result

    def _parse_llm_response(
            self,
            response: str,
            context: PlaylistContext,
            generation_time: float
    ) -> Playlist:
        """Parse LLM response into structured playlist"""

        # Extract playlist title
        title = self._extract_playlist_title(response) or f"RAGa Mix: {context.primary_mood or 'Vibes'}"

        # Extract vibe summary/description
        description = self._extract_description(response) or f"A playlist for {context.original_prompt}"

        # Extract songs
        songs = self._extract_songs(response)

        if not songs:
            raise ValueError("Failed to extract any songs from LLM response")

        # Create playlist object
        playlist = Playlist(
            id=str(uuid.uuid4()),
            title=title,
            description=description,
            songs=songs,
            context=context,
            generation_time_ms=int(generation_time * 1000),
            model_used=self.llm_client.model
        )

        return playlist

    def _extract_playlist_title(self, response: str) -> Optional[str]:
        """Extract playlist title from response"""
        # Try different patterns
        patterns = [
            r'PLAYLIST TITLE:\s*(.+?)(?:\n|$)',
            r'PLAYLIST:\s*(.+?)(?:\n|$)',
            r'Title:\s*(.+?)(?:\n|$)',
            r'\*\*(.+?)\*\*'  # Bold text as title
        ]

        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        return None

    def _extract_description(self, response: str) -> Optional[str]:
        """Extract playlist description/vibe summary"""
        patterns = [
            r'VIBE SUMMARY:\s*(.+?)(?:\n|$)',
            r'Description:\s*(.+?)(?:\n|$)',
            r'Summary:\s*(.+?)(?:\n|$)'
        ]

        for pattern in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                return match.group(1).strip()

        return None

    def _extract_songs(self, response: str) -> List[Song]:
        """Extract songs from LLM response"""
        songs = []

        # Pattern to match songs in various formats
        patterns = [
            # Format: 1. "Song Title" - Artist Name
            r'(\d+)\.\s*"([^"]+)"\s*[-–]\s*([^\n]+?)(?:\n|$)',
            # Format: 1. Song Title - Artist Name
            r'(\d+)\.\s*([^-–]+?)\s*[-–]\s*([^\n]+?)(?:\n|$)',
            # Format with explanation: 1. "Song" - Artist → explanation
            r'(\d+)\.\s*"([^"]+)"\s*[-–]\s*([^\n→]+?)(?:\s*→\s*(.+?))?(?:\n|$)'
        ]

        # Try each pattern
        for pattern in patterns:
            matches = re.findall(pattern, response, re.MULTILINE)
            if matches:
                for match in matches:
                    if len(match) >= 3:
                        number = match[0]
                        title = match[1].strip().strip('"')
                        artist = match[2].strip()

                        # Extract explanation if present
                        explanation = None
                        if len(match) > 3 and match[3]:
                            explanation = match[3].strip()
                        else:
                            # Try to find explanation on next line
                            exp_pattern = rf'{number}\..*?\n\s*(?:→|Why:|Reason:)\s*(.+?)(?:\n|$)'
                            exp_match = re.search(exp_pattern, response, re.MULTILINE | re.DOTALL)
                            if exp_match:
                                explanation = exp_match.group(1).strip()

                        # Clean up artist name (remove trailing punctuation)
                        artist = artist.rstrip('.,;:')

                        # Create song object
                        song = Song(
                            title=title,
                            artist=artist,
                            explanation=explanation
                        )
                        songs.append(song)

                # If we found songs, stop trying other patterns
                if songs:
                    break

        # If no songs found with patterns, try a more lenient approach
        if not songs:
            lines = response.split('\n')
            for line in lines:
                # Look for lines that might be songs
                if re.match(r'\d+\.', line) and (' - ' in line or ' – ' in line):
                    # Basic extraction
                    parts = re.split(r' [-–] ', line, 1)
                    if len(parts) == 2:
                        title_part = parts[0].strip()
                        artist_part = parts[1].strip()

                        # Remove number and quotes
                        title = re.sub(r'^\d+\.\s*', '', title_part).strip('"')

                        song = Song(title=title, artist=artist_part)
                        songs.append(song)

        return songs

    def print_playlist(self, playlist: Playlist):
        """Pretty print a playlist"""
        print(f"\n{'=' * 60}")
        print(f"🎵 {playlist.title}")
        print(f"{'=' * 60}")
        print(f"📝 {playlist.description}")
        print(f"\n🎼 Tracks ({len(playlist.songs)} songs):")

        for i, song in enumerate(playlist.songs, 1):
            print(f"\n{i:2d}. \"{song.title}\" - {song.artist}")
            if song.explanation:
                print(f"    → {song.explanation}")

        print(f"\n⏱️  Generated in {playlist.generation_time_ms / 1000:.1f}s")
        print(f"🤖 Model: {playlist.model_used}")
        print(f"🎯 Confidence: {playlist.context.confidence_score:.2f}")


# Convenience function for quick testing
def generate_playlist(prompt: str, num_songs: int = 20) -> Playlist:
    """Quick function to generate a playlist"""
    generator = PlaylistGenerator()
    return generator.generate(prompt, num_songs)


# Test the complete system
if __name__ == "__main__":
    # Initialize generator
    generator = PlaylistGenerator()

    # Test prompts
    test_prompts = [
        "late night coding session with lo-fi vibes",
        "upbeat morning workout to get pumped",
        "rainy sunday afternoon jazz for reading",
        "music for getting over a breakup but finding hope"
    ]

    # Test with first prompt
    prompt = test_prompts[0]

    try:
        playlist = generator.generate(prompt, num_songs=10)  # Smaller for testing
        generator.print_playlist(playlist)

        # Save playlist for inspection
        output_path = Paths.GENERATED_PLAYLISTS_DIR
        output_path.mkdir(parents=True, exist_ok=True)

        playlist_file = output_path / f"{playlist.id}.json"
        with open(playlist_file, 'w') as f:
            # Convert to dict for JSON serialization
            playlist_dict = {
                "id": playlist.id,
                "title": playlist.title,
                "description": playlist.description,
                "songs": [
                    {
                        "title": song.title,
                        "artist": song.artist,
                        "explanation": song.explanation
                    }
                    for song in playlist.songs
                ],
                "context": {
                    "original_prompt": playlist.context.original_prompt,
                    "mood": playlist.context.primary_mood.value if playlist.context.primary_mood else None,
                    "energy": playlist.context.energy_level,
                    "confidence": playlist.context.confidence_score
                },
                "generation_time_ms": playlist.generation_time_ms,
                "model_used": playlist.model_used
            }
            json.dump(playlist_dict, f, indent=2)

        print(f"\n💾 Saved playlist to: {playlist_file}")

    except Exception as e:
        print(f"\n❌ Error generating playlist: {e}")
        import traceback

        traceback.print_exc()
