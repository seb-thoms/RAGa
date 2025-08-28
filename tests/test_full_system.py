"""Test the complete RAGa system end-to-end"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.core.playlist_generator import PlaylistGenerator


def test_raga_system():
    """Test the complete playlist generation system"""

    print("🎵 RAGa Complete System Test")
    print("=" * 60)

    # Initialize generator
    print("Initializing RAGa...")
    generator = PlaylistGenerator()

    # Test prompts covering different scenarios
    test_prompts = [
        # High confidence - direct match
        {
            "prompt": "late night coding session",
            "expected": "Should use focused work template with low energy"
        },

        # Metaphorical - needs semantic understanding
        {
            "prompt": "music that feels like warm honey on a sunday morning",
            "expected": "Should understand warmth, comfort, slow pace"
        },

        # Complex with constraints
        {
            "prompt": "upbeat jazz for cooking italian dinner but nothing too fast or with vocals",
            "expected": "Should balance upbeat with constraints"
        },

        # Emotional journey
        {
            "prompt": "getting through a tough breakup but ready to heal",
            "expected": "Should create emotional progression"
        },

        # Low confidence - discovery
        {
            "prompt": "something interesting and different",
            "expected": "Should use discovery template"
        }
    ]

    # Test each prompt
    for i, test_case in enumerate(test_prompts[:2], 1):  # Just first 2 for quick test
        print(f"\n\n{'=' * 60}")
        print(f"TEST {i}: {test_case['prompt']}")
        print(f"Expected: {test_case['expected']}")
        print(f"{'=' * 60}")

        try:
            # Generate playlist
            playlist = generator.generate(
                test_case["prompt"],
                num_songs=5  # Small for testing
            )

            # Display results
            generator.print_playlist(playlist)

            # Show what happened under the hood
            print(f" Under the Hood:")
            print(f"   - Parse Method: {playlist.context.parsing_notes[0]}")
            print(f"   - Template Used: Check prompt_components")
            print(f"   - Confidence: {playlist.context.confidence_score:.2f}")
            print(f"   - Primary Mood: {playlist.context.primary_mood}")
            print(f"   - Energy: {playlist.context.energy_level}")
            print(f"   - Genres: {playlist.context.genres}")

        except Exception as e:
            print(f" Error: {e}")
            import traceback
            traceback.print_exc()

    print("\n\nTest complete!")


def interactive_mode():
    """Interactive playlist generation"""
    print("\n🎵 RAGa Interactive Mode")
    print("=" * 60)
    print("Enter your playlist request, or 'quit' to exit")
    print("Examples:")
    print("  - late night coding vibes")
    print("  - upbeat morning workout")
    print("  - music for a rainy day")
    print("  - getting over someone but finding hope")
    print("=" * 60)

    generator = PlaylistGenerator()

    while True:
        print("\n")
        prompt = input("🎵 Your request: ").strip()

        if prompt.lower() in ['quit', 'exit', 'q']:
            print("Thanks for using RAGa!")
            break

        if not prompt:
            print("Please enter a playlist request!")
            continue

        try:
            print("\n⏳ Generating your playlist...")
            playlist = generator.generate(prompt, num_songs=10)
            generator.print_playlist(playlist)

        except Exception as e:
            print(f" Error: {e}")
            print("Please try a different request!")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_mode()
    else:
        test_raga_system()
