"""Test the complete RAGa system with Spotify integration"""
from pathlib import Path
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.core.playlist_generator import PlaylistGenerator
from src.music.music_service import MusicServiceFactory
from src.config import Config


def test_spotify_integration():
    """Test the complete system with Spotify"""

    print("🎵 RAGa + Spotify Integration Test")
    print("=" * 60)

    # Check if Spotify is configured
    if not Config.SPOTIFY_CLIENT_ID:
        print("\n❌ Spotify not configured!")
        print("Please add to your .env file:")
        print("SPOTIFY_CLIENT_ID=your_client_id")
        print("SPOTIFY_CLIENT_SECRET=your_client_secret")
        return

    # Initialize with Spotify
    try:
        print("\n🔄 Initializing Spotify service...")
        music_service = MusicServiceFactory.create("spotify")

        print("🔄 Initializing playlist generator...")
        generator = PlaylistGenerator(music_service=music_service)

    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        return

    # Test scenarios
    test_prompts = [
        {
            "prompt": "classic rock road trip anthems",
            "songs": 10,
            "description": "Should find well-known rock songs perfect for driving"
        },
        {
            "prompt": "lo-fi hip hop beats for studying",
            "songs": 8,
            "description": "Should find chill, instrumental hip-hop tracks"
        },
        {
            "prompt": "upbeat morning motivation",
            "songs": 5,
            "description": "Should find energetic, positive songs"
        }
    ]

    # Run first test
    test = test_prompts[0]
    print(f"\n\n{'=' * 60}")
    print(f"TEST: {test['prompt']}")
    print(f"Expected: {test['description']}")
    print(f"{'=' * 60}")

    try:
        # Generate playlist with Spotify
        playlist = generator.generate(
            test['prompt'],
            num_songs=test['songs'],
            create_spotify=True
        )

        # Display results
        print(f"\n📋 Generated Playlist: {playlist.title}")
        print(f"{'=' * 60}")

        for i, song in enumerate(playlist.songs, 1):
            status = "✅" if song.spotify_id else "❌"
            print(f"{status} {i}. {song.title} - {song.artist}")
            if song.explanation:
                print(f"     → {song.explanation}")
            if song.spotify_id:
                print(f"     🆔 Spotify ID: {song.spotify_id}")

        if hasattr(playlist, 'spotify_url') and playlist.spotify_url:
            print(f"\n🎧 PLAY NOW: {playlist.spotify_url}")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Clean up
        if 'music_service' in locals():
            music_service.close()


def interactive_spotify_mode():
    """Interactive mode with Spotify integration"""
    print("\n🎵 RAGa Interactive Mode (with Spotify)")
    print("=" * 60)

    # Check configuration
    if not Config.SPOTIFY_CLIENT_ID:
        print("❌ Please configure Spotify in your .env file first!")
        return

    # Initialize
    try:
        music_service = MusicServiceFactory.create("spotify")
        generator = PlaylistGenerator(music_service=music_service)
    except Exception as e:
        print(f"❌ Failed to initialize: {e}")
        return

    print("Enter your playlist request, or 'quit' to exit")
    print("Example: 'energetic workout music'")
    print("=" * 60)

    while True:
        print("\n")
        prompt = input("🎵 Your request: ").strip()

        if prompt.lower() in ['quit', 'exit', 'q']:
            print("👋 Thanks for using RAGa!")
            break

        if not prompt:
            continue

        # Ask about Spotify
        create_spotify = input("Create Spotify playlist? (y/n): ").lower() == 'y'

        try:
            print("\n⏳ Generating your playlist...")
            playlist = generator.generate(
                prompt,
                num_songs=15,
                create_spotify=create_spotify
            )

            # Show summary
            generator.print_playlist(playlist)

            if hasattr(playlist, 'spotify_url') and playlist.spotify_url:
                print(f"\n🎧 PLAY NOW: {playlist.spotify_url}")

        except Exception as e:
            print(f"\n❌ Error: {e}")

    # Clean up
    music_service.close()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_spotify_mode()
    else:
        test_spotify_integration()
