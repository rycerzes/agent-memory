#!/usr/bin/env python3
"""
Base test utilities for memory system tests
"""

import logging
import time
import traceback
import uuid
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class TestResults:
    """Track test results and provide summary"""

    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []
        self.start_time = time.time()

    def add_pass(self, test_name: str):
        self.passed += 1
        logger.info(f"PASS: {test_name}")

    def add_fail(self, test_name: str, error: str):
        self.failed += 1
        self.errors.append(f"{test_name}: {error}")
        logger.error(f"FAIL: {test_name} - {error}")

    def summary(self) -> str:
        duration = time.time() - self.start_time
        total = self.passed + self.failed

        summary = f"""
{"=" * 60}
TEST SUMMARY
{"=" * 60}
Total Tests: {total}
Passed: {self.passed}
Failed: {self.failed}
Duration: {duration:.2f}s
Success Rate: {(self.passed / total * 100) if total > 0 else 0:.1f}%
"""

        if self.errors:
            summary += "\nFAILED TESTS:\n" + "\n".join(
                [f"- {error}" for error in self.errors]
            )

        return summary


class BaseTestClient:
    """Base test client with common functionality"""

    def __init__(self, verbose: bool = False):
        load_dotenv()
        self.verbose = verbose
        self.results = TestResults()

        # Test data
        self.test_user_id = f"test_user_{uuid.uuid4().hex[:8]}"
        self.test_agent_id = f"test_agent_{uuid.uuid4().hex[:8]}"
        self.test_run_id = f"test_run_{uuid.uuid4().hex[:8]}"

        if verbose:
            logging.getLogger().setLevel(logging.DEBUG)

    def run_test(self, test_func, test_name: str):
        """Run a single test and track results"""
        try:
            test_func()
            self.results.add_pass(test_name)
        except Exception as e:
            error_msg = str(e)
            if self.verbose:
                error_msg += f"\n{traceback.format_exc()}"
            self.results.add_fail(test_name, error_msg)

    def print_summary(self):
        """Print test summary"""
        print(self.results.summary())

    def success(self) -> bool:
        """Return True if all tests passed"""
        return self.results.failed == 0
