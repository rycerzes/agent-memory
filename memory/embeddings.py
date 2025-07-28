import os
from typing import Optional, Literal

from google import genai
from google.genai import types


DEFAULT_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIMS = 768
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


class gemini_embedding:
    """Gemini embedder using Google Generative AI."""

    def __init__(self, config=None):
        """Initialize the Gemini embedder.

        Args:
            config: Optional config object with model, embedding_dims, and api_key attributes
        """
        self.model = DEFAULT_MODEL
        self.embedding_dims = DEFAULT_EMBEDDING_DIMS

        if config:
            self.model = getattr(config, "model", DEFAULT_MODEL)
            self.embedding_dims = getattr(
                config, "embedding_dims", DEFAULT_EMBEDDING_DIMS
            )
            api_key = getattr(config, "api_key", GOOGLE_API_KEY)
        else:
            api_key = GOOGLE_API_KEY

        if not api_key:
            raise ValueError(
                "Google API key is required. Set GOOGLE_API_KEY environment variable or provide it in config."
            )

        self.client = genai.Client(api_key=api_key)

    def embed(
        self,
        text: str,
        memory_action: Optional[Literal["add", "search", "update"]] = None,
    ) -> list:
        """Get the embedding for the given text.

        Args:
            text (str): The text to embed.
            memory_action (optional): The type of embedding to use. Must be one of "add", "search", or "update". Defaults to None.

        Returns:
            list: The embedding vector.
        """
        text = text.replace("\n", " ")

        config = types.EmbedContentConfig(output_dimensionality=self.embedding_dims)

        response = self.client.models.embed_content(
            model=self.model, contents=text, config=config
        )

        return response.embeddings[0].values
