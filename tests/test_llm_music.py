"""Test LLM's music understanding capabilities"""
from src.llm.ollama_client import OllamaClient


def test_music_generation():
    client = OllamaClient()

    test_prompts = [
        "energetic music for morning workout",
        "calm piano music for studying",
        "nostalgic 90s songs for a road trip",
        "upbeat songs for cooking Italian food"
    ]

    for prompt in test_prompts:
        print(f"\n{'=' * 50}")
        print(f"Prompt: {prompt}")
        print(f"{'=' * 50}")

        result = client.generate(
            prompt=f"Suggest 3 songs for: {prompt}. Format each as 'Song - Artist' on a new line.",
            temperature=0.7
        )

        if result["success"]:
            print(result["response"])
        else:
            print(f"Error: {result['error']}")


if __name__ == "__main__":
    test_music_generation()
