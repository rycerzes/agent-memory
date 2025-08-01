#!/usr/bin/env python3
"""
Test script for Graph Store
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from memory.config import MemoryConfig
from memory.graph_store import Neo4jGraphStore
from base_test import BaseTestClient, logger


class GraphStoreTestClient(BaseTestClient):
    """Test client for Graph Store"""

    def __init__(self, config: MemoryConfig = None, verbose: bool = False):
        super().__init__(verbose)
        self.config = config or MemoryConfig()
        self.graph_store = None

    def test_all(self):
        """Run all graph store tests"""
        logger.info("Testing Graph Store...")

        try:
            self.graph_store = Neo4jGraphStore(self.config)
            self.run_test(self._test_graph_stats_empty, "Graph: Get stats (empty)")
            self.run_test(self._test_graph_add_memory, "Graph: Add memory")
            self.run_test(self._test_graph_search_memory, "Graph: Search memory")
            self.run_test(self._test_graph_get_all, "Graph: Get all memories")
            self.run_test(self._test_graph_stats, "Graph: Get stats (with data)")
            self.run_test(self._test_graph_update_memory, "Graph: Update memory")
        except Exception as e:
            self.results.add_fail("Graph Store Initialization", str(e))

    def _test_graph_stats_empty(self):
        """Test getting graph statistics on empty database"""
        stats = self.graph_store.get_stats(self.test_user_id)
        assert isinstance(stats, dict), "Should return stats dictionary"
        assert stats["nodes"] == 0, "Empty database should have 0 nodes"
        assert stats["relationships"] == 0, "Empty database should have 0 relationships"

        if self.verbose:
            logger.debug(f"Empty graph stats: {stats}")

    def _test_graph_add_memory(self):
        """Test adding memory to graph"""
        text = "Alice is a software engineer who works at Google and loves Python programming"

        result = self.graph_store.add_memory(text, self.test_user_id)
        assert "added_entities" in result, "Should return added entities"

        if self.verbose:
            logger.debug(f"Graph add result: {result}")

    def _test_graph_search_memory(self):
        """Test searching graph memory"""
        query = "Alice software engineer"

        results = self.graph_store.search_memory(query, self.test_user_id, limit=5)
        assert isinstance(results, list), "Should return list of results"

        if self.verbose:
            logger.debug(f"Graph search found {len(results)} results")

    def _test_graph_get_all(self):
        """Test getting all graph memories"""
        results = self.graph_store.get_all_memories(self.test_user_id, limit=10)
        assert isinstance(results, list), "Should return list of memories"

        if self.verbose:
            logger.debug(f"Graph get_all found {len(results)} memories")

    def _test_graph_update_memory(self):
        """Test updating graph memory"""
        success = self.graph_store.update_memory(
            source="Alice",
            destination="Google",
            old_relationship="works_at",
            new_relationship="senior_engineer_at",
            user_id=self.test_user_id,
        )

        if self.verbose:
            logger.debug(f"Graph update result: {success}")

    def _test_graph_stats(self):
        """Test getting graph statistics with data"""
        stats = self.graph_store.get_stats(self.test_user_id)
        assert isinstance(stats, dict), "Should return stats dictionary"
        assert stats["nodes"] >= 0, "Should have node count"
        assert stats["relationships"] >= 0, "Should have relationship count"

        if self.verbose:
            logger.debug(f"Graph stats with data: {stats}")

    def reset(self):
        """Reset graph store"""
        if self.graph_store:
            self.graph_store.reset()


def main():
    parser = argparse.ArgumentParser(description="Test Graph Store")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--reset", "-r", action="store_true", help="Reset before testing")

    args = parser.parse_args()

    try:
        config = MemoryConfig()
        client = GraphStoreTestClient(config=config, verbose=args.verbose)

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
