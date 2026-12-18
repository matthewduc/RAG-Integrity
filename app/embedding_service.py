
import os

import httpx


OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://host.docker.internal:11434"
)

EMBED_MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "nomic-embed-text:latest"
)


async def generate_embeddings(
    texts: list[str]
) -> list[list[float]]:
    """
    Generate one embedding vector per input text.
    """

    payload = {
        "model": EMBED_MODEL,
        "input": texts
    }

    try:
        async with httpx.AsyncClient(
            timeout=120.0
        ) as client:

            response = await client.post(
                f"{OLLAMA_BASE_URL}/api/embed",
                json=payload
            )

            response.raise_for_status()

        result = response.json()

        embeddings = result["embeddings"]

        if len(embeddings) != len(texts):
            raise ValueError(
                "Embedding count does not match input count"
            )

        dimensions = len(embeddings[0])

        if any(len(vector) != dimensions for vector in embeddings):
            raise ValueError(
                "Inconsistent embedding dimensions"
            )

        return embeddings

    except httpx.HTTPError as exc:
        raise RuntimeError(
            "Unable to generate embeddings through Ollama"
        ) from exc

