#!/usr/bin/env python3
"""
Test script for Memory System
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from memory.config import MemoryConfig, MemoryType
from memory.memory_system import Memory
from base_test import BaseTestClient, logger


class MemoryTestClient(BaseTestClient):
    """Test client for Memory System"""

    def __init__(self, config: MemoryConfig = None, verbose: bool = False):
        super().__init__(verbose)
        self.config = config or MemoryConfig()
        self.memory = None
        self.test_memory_id = None

    def test_all(self):
        """Run all memory tests"""
        logger.info("Testing Memory System...")

        try:
            self.memory = Memory(self.config)
            self.run_test(self._test_memory_add, "Memory: Add messages")
            self.run_test(self._test_memory_get, "Memory: Get by ID")
            self.run_test(self._test_memory_search, "Memory: Search")
            self.run_test(self._test_memory_update, "Memory: Update")
            self.run_test(self._test_memory_get_all, "Memory: Get all")
            self.run_test(self._test_memory_delete, "Memory: Delete")
            self.run_test(self._test_memory_procedural, "Memory: Procedural memory")
            self.run_test(self._test_memory_history, "Memory: History")
        except Exception as e:
            self.results.add_fail("Memory System Initialization", str(e))

    def _test_memory_add(self):
        """Test adding memories"""
        messages = [
            {"role": "user", "content": "My name is Alice and I love pizza"},
            {
                "role": "assistant",
                "content": "Nice to meet you Alice! Pizza is delicious.",
            },
        ]

        result = self.memory.add(
            messages=messages,
            user_id=self.test_user_id,
            metadata={"test": "add_simple"},
        )

        assert "results" in result, "Add result should contain 'results' key"
        assert len(result["results"]) > 0, "Should have added at least one memory"

        self.test_memory_id = result["results"][0]["id"]

        if self.verbose:
            logger.debug(f"Add result: {result}")

    def _test_memory_get(self):
        """Test getting memory by ID"""
        if not self.test_memory_id:
            raise Exception("No test memory ID available")

        memory = self.memory.get(self.test_memory_id)
        assert memory is not None, "Should retrieve memory"
        assert memory["id"] == self.test_memory_id, "ID should match"
        assert "memory" in memory, "Should contain memory text"

        if self.verbose:
            logger.debug(f"Retrieved memory: {memory}")

    def _test_memory_search(self):
        """Test searching memories"""
        results = self.memory.search(
            query="Alice pizza", user_id=self.test_user_id, limit=5
        )

        assert "results" in results, "Search should return results dict"
        assert len(results["results"]) > 0, "Should find at least one memory"

        for result in results["results"]:
            assert "id" in result, "Result should have ID"
            assert "memory" in result, "Result should have memory text"

        if self.verbose:
            logger.debug(f"Search results: {results}")

    def _test_memory_update(self):
        """Test updating memory"""
        if not self.test_memory_id:
            raise Exception("No test memory ID available")

        new_data = "Alice loves both pizza and pasta"
        result = self.memory.update(self.test_memory_id, new_data)

        assert "message" in result, "Update should return success message"

        updated_memory = self.memory.get(self.test_memory_id)
        assert updated_memory["memory"] == new_data, "Memory should be updated"

        if self.verbose:
            logger.debug(f"Update result: {result}")

    def _test_memory_get_all(self):
        """Test getting all memories"""
        results = self.memory.get_all(user_id=self.test_user_id, limit=10)

        assert "results" in results, "get_all should return results dict"
        assert len(results["results"]) > 0, "Should have memories"

        if self.verbose:
            logger.debug(f"Get all results: {len(results['results'])} memories")

    def _test_memory_delete(self):
        """Test deleting memory"""
        if not self.test_memory_id:
            raise Exception("No test memory ID available")

        result = self.memory.delete(self.test_memory_id)
        assert "message" in result, "Delete should return success message"

        deleted_memory = self.memory.get(self.test_memory_id)
        assert deleted_memory is None, "Memory should be deleted"

        if self.verbose:
            logger.debug(f"Delete result: {result}")

    def _test_memory_procedural(self):
        """Test procedural memory creation"""
        messages = [
            {"role": "user", "content": "How do I make coffee?"},
            {
                "role": "assistant",
                "content": "1. Boil water 2. Add coffee grounds 3. Pour water 4. Wait 4 minutes 5. Serve",
            },
        ]

        result = self.memory.add(
            messages=messages,
            agent_id=self.test_agent_id,
            memory_type=MemoryType.PROCEDURAL.value,
            metadata={"procedure": "coffee_making"},
        )

        assert "results" in result, "Procedural memory should return results"
        assert len(result["results"]) > 0, "Should create procedural memory"

        if self.verbose:
            logger.debug(f"Procedural memory result: {result}")

    def _test_memory_history(self):
        """Test memory history"""
        messages = [{"role": "user", "content": "My favorite color is blue and I work as a software engineer"}]
        add_result = self.memory.add(messages=messages, user_id=self.test_user_id)
        
        if not add_result.get("results") or len(add_result["results"]) == 0:
            messages = [{"role": "user", "content": "Test history memory for direct storage"}]
            add_result = self.memory.add(messages=messages, user_id=self.test_user_id, infer=False)
        
        assert len(add_result["results"]) > 0, "Should have created at least one memory"
        memory_id = add_result["results"][0]["id"]

        self.memory.update(memory_id, "Updated test history memory")

        history = self.memory.history(memory_id)
        assert len(history) >= 2, "Should have ADD and UPDATE history entries"

        for entry in history:
            assert "event" in entry, "History entry should have event"
            assert "memory_id" in entry, "History entry should have memory_id"

        if self.verbose:
            logger.debug(f"History entries: {len(history)}")

    def reset(self):
        """Reset memory system"""
        if self.memory:
            self.memory.reset()


def main():
    parser = argparse.ArgumentParser(description="Test Memory System")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--reset", "-r", action="store_true", help="Reset before testing")

    args = parser.parse_args()

    try:
        config = MemoryConfig()
        client = MemoryTestClient(config=config, verbose=args.verbose)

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
