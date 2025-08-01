#!/usr/bin/env python3
"""
Test script for Database Manager
"""

import argparse
import sys
import uuid
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.config import MemoryConfig
from memory.db_manager import PgsqlManager
from base_test import BaseTestClient, logger


class DatabaseManagerTestClient(BaseTestClient):
    """Test client for Database Manager"""

    def __init__(self, config: MemoryConfig = None, verbose: bool = False):
        super().__init__(verbose)
        self.config = config or MemoryConfig()
        self.db_manager = None
        self.test_db_memory_id = None

    def test_all(self):
        """Run all database manager tests"""
        logger.info("Testing Database Manager...")

        try:
            self.db_manager = PgsqlManager(self.config.database.url)
            self.run_test(self._test_db_add_history, "Database: Add history")
            self.run_test(self._test_db_get_history, "Database: Get history")
        except Exception as e:
            self.results.add_fail("Database Manager Initialization", str(e))

    def _test_db_add_history(self):
        """Test adding history record"""
        memory_id = f"test_memory_{uuid.uuid4().hex[:8]}"

        self.db_manager.add_history(
            memory_id=memory_id,
            old_memory=None,
            new_memory="Test memory content",
            event="ADD",
            actor_id=self.test_user_id,
            role="user",
        )

        self.test_db_memory_id = memory_id

        if self.verbose:
            logger.debug(f"Added history for memory: {memory_id}")

    def _test_db_get_history(self):
        """Test getting history records"""
        if not self.test_db_memory_id:
            raise Exception("No test memory ID for database")

        history = self.db_manager.get_history(self.test_db_memory_id)
        assert isinstance(history, list), "Should return list"
        assert len(history) > 0, "Should have history records"

        for record in history:
            assert "memory_id" in record, "Record should have memory_id"
            assert "event" in record, "Record should have event"

        if self.verbose:
            logger.debug(f"Retrieved {len(history)} history records")

    def reset(self):
        """Reset database"""
        if self.db_manager:
            self.db_manager.reset()


def main():
    parser = argparse.ArgumentParser(description="Test Database Manager")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--reset", "-r", action="store_true", help="Reset before testing")

    args = parser.parse_args()

    try:
        config = MemoryConfig()
        client = DatabaseManagerTestClient(config=config, verbose=args.verbose)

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
