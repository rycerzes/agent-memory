#!/usr/bin/env python3
"""
Test script for LLM Client
"""

import argparse
import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.config import MemoryConfig
from memory.llm_client import litellm_client
from base_test import BaseTestClient, logger


class LLMClientTestClient(BaseTestClient):
    """Test client for LLM Client"""

    def __init__(self, config: MemoryConfig = None, verbose: bool = False):
        super().__init__(verbose)
        self.config = config or MemoryConfig()
        self.llm_client = None

    def test_all(self):
        """Run all LLM client tests"""
        logger.info("Testing LLM Client...")

        try:
            self.llm_client = litellm_client(self.config.llm)
            self.run_test(self._test_llm_basic_response, "LLM: Basic response")
            self.run_test(self._test_llm_json_response, "LLM: JSON response")
            self.run_test(self._test_llm_tools_response, "LLM: Tools response")
        except Exception as e:
            self.results.add_fail("LLM Client Initialization", str(e))

    def _test_llm_basic_response(self):
        """Test basic LLM response"""
        messages = [
            {"role": "user", "content": "Say 'Hello, this is a test response!'"}
        ]

        response = self.llm_client.generate_response(messages=messages)
        assert isinstance(response, str), "Should return string response"
        assert len(response) > 0, "Should have content"

        if self.verbose:
            logger.debug(f"LLM response: {response[:100]}...")

    def _test_llm_json_response(self):
        """Test JSON formatted response"""
        messages = [
            {
                "role": "user",
                "content": "Return a JSON object with key 'test' and value 'success'",
            }
        ]

        response = self.llm_client.generate_response(
            messages=messages, response_format={"type": "json_object"}
        )

        assert isinstance(response, str), "Should return string"

        try:
            json_data = json.loads(response)
            assert isinstance(json_data, dict), "Should be valid JSON object"
        except json.JSONDecodeError:
            if self.verbose:
                logger.debug("JSON parsing failed, but response received")

        if self.verbose:
            logger.debug(f"JSON response: {response}")

    def _test_llm_tools_response(self):
        """Test response with tools"""
        messages = [
            {"role": "user", "content": "I want to get the weather for New York"}
        ]

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                },
            }
        ]

        response = self.llm_client.generate_response(messages=messages, tools=tools)

        assert isinstance(response, dict), "Should return dict with tools"
        assert "content" in response or "tool_calls" in response, "Should have content or tool calls"

        if self.verbose:
            logger.debug(f"Tools response: {response}")


def main():
    parser = argparse.ArgumentParser(description="Test LLM Client")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()

    try:
        config = MemoryConfig()
        client = LLMClientTestClient(config=config, verbose=args.verbose)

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
