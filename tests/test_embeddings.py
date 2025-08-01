#!/usr/bin/env python3
"""
Test script for Embeddings
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from memory.config import MemoryConfig
from memory.embeddings import gemini_embedding
from base_test import BaseTestClient, logger


class EmbeddingsTestClient(BaseTestClient):
    """Test client for Embeddings"""

    def __init__(self, config: MemoryConfig = None, verbose: bool = False):
        super().__init__(verbose)
        self.config = config or MemoryConfig()
        self.embeddings = None

    def test_all(self):
        """Run all embeddings tests"""
        logger.info("Testing Embeddings...")

        try:
            self.embeddings = gemini_embedding(self.config.embedder)
            self.run_test(self._test_embeddings_basic, "Embeddings: Basic embedding")
            self.run_test(self._test_embeddings_actions, "Embeddings: Different actions")
        except Exception as e:
            self.results.add_fail("Embeddings Initialization", str(e))

    def _test_embeddings_basic(self):
        """Test basic embedding generation"""
        text = "Hello world, this is a test sentence for embedding."

        embedding = self.embeddings.embed(text)
        assert isinstance(embedding, list), "Should return list"
        assert len(embedding) > 0, "Should have dimensions"
        assert all(isinstance(x, (int, float)) for x in embedding), "Should contain numbers"

        if self.verbose:
            logger.debug(f"Embedding dimensions: {len(embedding)}")

    def _test_embeddings_actions(self):
        """Test embedding with different actions"""
        text = "Test text for different embedding actions"

        for action in ["add", "search", "update"]:
            embedding = self.embeddings.embed(text, memory_action=action)
            assert isinstance(embedding, list), f"Should return list for action {action}"
            assert len(embedding) > 0, f"Should have dimensions for action {action}"

        if self.verbose:
            logger.debug("Tested all embedding actions")


def main():
    parser = argparse.ArgumentParser(description="Test Embeddings")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()

    try:
        config = MemoryConfig()
        client = EmbeddingsTestClient(config=config, verbose=args.verbose)

        client.test_all()
        client.print_summary()

        sys.exit(0 if client.success() else 1)

    except KeyboardInterrupt:
        logger.info("Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Test runner failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
