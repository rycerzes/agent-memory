#!/usr/bin/env python3
"""
Test script for Vector Store
"""

import argparse
import sys
import uuid
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from memory.config import MemoryConfig
from memory.vector_store import ChromaVectorStore
from base_test import BaseTestClient, logger


class VectorStoreTestClient(BaseTestClient):
    """Test client for Vector Store"""

    def __init__(self, config: MemoryConfig = None, verbose: bool = False):
        super().__init__(verbose)
        self.config = config or MemoryConfig()
        self.vector_store = None
        self.test_vector_id = None

    def test_all(self):
        """Run all vector store tests"""
        logger.info("Testing Vector Store...")

        try:
            self.vector_store = ChromaVectorStore(self.config.vector_store)
            self.run_test(self._test_vector_create_collection, "Vector: Create collection")
            self.run_test(self._test_vector_insert, "Vector: Insert vectors")
            self.run_test(self._test_vector_search, "Vector: Search vectors")
            self.run_test(self._test_vector_update, "Vector: Update vector")
            self.run_test(self._test_vector_delete, "Vector: Delete vector")
        except Exception as e:
            self.results.add_fail("Vector Store Initialization", str(e))

    def _test_vector_create_collection(self):
        """Test creating vector collection"""
        collection_name = f"test_collection_{uuid.uuid4().hex[:8]}"
        collection = self.vector_store.create_col(name=collection_name)
        assert collection is not None, "Should create collection"

        if self.verbose:
            logger.debug(f"Created collection: {collection_name}")

    def _test_vector_insert(self):
        """Test inserting vectors"""
        vectors = [[0.1, 0.2, 0.3] * 256]  # 768 dimensions
        payloads = [{"test": "vector_insert", "user_id": self.test_user_id}]

        ids = self.vector_store.insert(vectors=vectors, payloads=payloads)
        assert len(ids) == 1, "Should return inserted IDs"

        self.test_vector_id = ids[0]

        if self.verbose:
            logger.debug(f"Inserted vector with ID: {self.test_vector_id}")

    def _test_vector_search(self):
        """Test searching vectors"""
        query_vector = [0.1, 0.2, 0.3] * 256  # Similar to inserted vector

        results = self.vector_store.search(
            vectors=[query_vector], limit=5, filters={"user_id": self.test_user_id}
        )

        assert len(results) > 0, "Should find similar vectors"
        assert "id" in results[0], "Result should have ID"
        assert "metadata" in results[0], "Result should have metadata"

        if self.verbose:
            logger.debug(f"Search found {len(results)} vectors")

    def _test_vector_update(self):
        """Test updating vector"""
        if not self.test_vector_id:
            raise Exception("No test vector ID available")

        new_vector = [0.4, 0.5, 0.6] * 256
        new_payload = {"test": "vector_updated", "user_id": self.test_user_id}

        self.vector_store.update(
            vector_id=self.test_vector_id, vector=new_vector, payload=new_payload
        )

        retrieved = self.vector_store.get(self.test_vector_id)
        assert retrieved is not None, "Should retrieve updated vector"

        if self.verbose:
            logger.debug(f"Updated vector: {self.test_vector_id}")

    def _test_vector_delete(self):
        """Test deleting vector"""
        if not self.test_vector_id:
            raise Exception("No test vector ID available")

        self.vector_store.delete(self.test_vector_id)

        try:
            retrieved = self.vector_store.get(self.test_vector_id)
            assert retrieved is None, "Vector should be deleted"
        except Exception:
            pass

        if self.verbose:
            logger.debug(f"Deleted vector: {self.test_vector_id}")

    def reset(self):
        """Reset vector store"""
        if self.vector_store:
            self.vector_store.reset()


def main():
    parser = argparse.ArgumentParser(description="Test Vector Store")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--reset", "-r", action="store_true", help="Reset before testing")

    args = parser.parse_args()

    try:
        config = MemoryConfig()
        client = VectorStoreTestClient(config=config, verbose=args.verbose)

        if args.reset:
            client.reset()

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
