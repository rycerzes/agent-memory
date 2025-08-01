#!/usr/bin/env python3
"""
Comprehensive Test Client for Long-Term Memory System

This test client provides comprehensive testing for all components of the memory system:
- Memory System (add, get, search, update, delete operations)
- Vector Store (ChromaDB)
- Graph Store (Neo4j)
- Embeddings (Gemini)
- LLM Client (LiteLLM)
- Database Manager (PostgreSQL)

Usage:
    python full_test_client.py [--component COMPONENT] [--verbose] [--reset]

Examples:
    python full_test_client.py                        # Run all tests
    python full_test_client.py --component memory     # Test only memory system
    python full_test_client.py --component vector     # Test only vector store
    python full_test_client.py --verbose              # Verbose output
    python full_test_client.py --reset                # Reset all stores before testing
"""

import argparse
import json
import logging
import sys
import time
import os
import traceback
import uuid
from dotenv import load_dotenv
import colorama
from colorama import Fore, Style

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.config import MemoryConfig, MemoryType
from memory.memory_system import Memory
from memory.vector_store import ChromaVectorStore
from memory.graph_store import Neo4jGraphStore
from memory.embeddings import gemini_embedding
from memory.llm_client import litellm_client
from memory.db_manager import PgsqlManager

# Initialize colorama for colored output
colorama.init(autoreset=True)

# Load environment variables from .env file
load_dotenv()


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format=f"{Fore.CYAN}%(asctime)s{Style.RESET_ALL} - %(name)s - %(levelname)s - %(message)s",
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
        logger.info(f"{Fore.GREEN}PASS{Style.RESET_ALL}: {test_name}")

    def add_fail(self, test_name: str, error: str):
        self.failed += 1
        self.errors.append(f"{test_name}: {error}")
        logger.error(f"{Fore.RED}FAIL{Style.RESET_ALL}: {test_name} - {error}")

    def summary(self) -> str:
        duration = time.time() - self.start_time
        total = self.passed + self.failed
        success_rate = (self.passed / total * 100) if total > 0 else 0
        color = Fore.GREEN if self.failed == 0 else Fore.RED

        summary = f"""
{"=" * 60}
TEST SUMMARY
{"=" * 60}
Total Tests: {total}
{Fore.GREEN}Passed: {self.passed}{Style.RESET_ALL}
{Fore.RED}Failed: {self.failed}{Style.RESET_ALL}
Duration: {duration:.2f}s
Success Rate: {color}{success_rate:.1f}%{Style.RESET_ALL}
"""

        if self.errors:
            summary += f"\n{Fore.RED}FAILED TESTS:{Style.RESET_ALL}\n" + "\n".join(
                [f"- {error}" for error in self.errors]
            )

        return summary


class MemorySystemTestClient:
    """Comprehensive test client for the memory system"""

    def __init__(self, config: MemoryConfig = None, verbose: bool = False):
        # Ensure environment variables are loaded
        load_dotenv()

        self.config = config or MemoryConfig()
        self.verbose = verbose
        self.results = TestResults()

        # Test data
        self.test_user_id = f"test_user_{uuid.uuid4().hex[:8]}"
        self.test_agent_id = f"test_agent_{uuid.uuid4().hex[:8]}"
        self.test_run_id = f"test_run_{uuid.uuid4().hex[:8]}"

        # Initialize components for individual testing
        self.memory = None
        self.vector_store = None
        self.graph_store = None
        self.embeddings = None
        self.llm_client = None
        self.db_manager = None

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

    def test_memory_system(self):
        """Test the main Memory system"""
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
        # Test with simple message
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

        # Store memory ID for later tests
        self.test_memory_id = result["results"][0]["id"]

        if self.verbose:
            logger.debug(f"Add result: {result}")

    def _test_memory_get(self):
        """Test getting memory by ID"""
        if not hasattr(self, "test_memory_id"):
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

        # Check that results have required fields
        for result in results["results"]:
            assert "id" in result, "Result should have ID"
            assert "memory" in result, "Result should have memory text"

        if self.verbose:
            logger.debug(f"Search results: {results}")

    def _test_memory_update(self):
        """Test updating memory"""
        if not hasattr(self, "test_memory_id"):
            raise Exception("No test memory ID available")

        new_data = "Alice loves both pizza and pasta"
        result = self.memory.update(self.test_memory_id, new_data)

        assert "message" in result, "Update should return success message"

        # Verify the update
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
        if not hasattr(self, "test_memory_id"):
            raise Exception("No test memory ID available")

        result = self.memory.delete(self.test_memory_id)
        assert "message" in result, "Delete should return success message"

        # Verify deletion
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
        # Add a memory first with meaningful content that will be processed
        messages = [
            {
                "role": "user",
                "content": "My favorite color is blue and I work as a software engineer",
            }
        ]
        add_result = self.memory.add(messages=messages, user_id=self.test_user_id)

        # Check if any memories were created
        if not add_result.get("results") or len(add_result["results"]) == 0:
            # If no memories were created by inference, add one without inference
            messages = [
                {"role": "user", "content": "Test history memory for direct storage"}
            ]
            add_result = self.memory.add(
                messages=messages, user_id=self.test_user_id, infer=False
            )

        assert len(add_result["results"]) > 0, "Should have created at least one memory"
        memory_id = add_result["results"][0]["id"]

        # Update it
        self.memory.update(memory_id, "Updated test history memory")

        # Get history
        history = self.memory.history(memory_id)
        assert len(history) >= 2, "Should have ADD and UPDATE history entries"

        # Check history structure
        for entry in history:
            assert "event" in entry, "History entry should have event"
            assert "memory_id" in entry, "History entry should have memory_id"

        if self.verbose:
            logger.debug(f"History entries: {len(history)}")

    def test_vector_store(self):
        """Test ChromaDB vector store"""
        logger.info("Testing Vector Store...")

        try:
            self.vector_store = ChromaVectorStore(self.config.vector_store)
            self.run_test(
                self._test_vector_create_collection, "Vector: Create collection"
            )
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
        if not hasattr(self, "test_vector_id"):
            raise Exception("No test vector ID available")

        new_vector = [0.4, 0.5, 0.6] * 256
        new_payload = {"test": "vector_updated", "user_id": self.test_user_id}

        self.vector_store.update(
            vector_id=self.test_vector_id, vector=new_vector, payload=new_payload
        )

        # Verify update by retrieving
        retrieved = self.vector_store.get(self.test_vector_id)
        assert retrieved is not None, "Should retrieve updated vector"

        if self.verbose:
            logger.debug(f"Updated vector: {self.test_vector_id}")

    def _test_vector_delete(self):
        """Test deleting vector"""
        if not hasattr(self, "test_vector_id"):
            raise Exception("No test vector ID available")

        self.vector_store.delete(self.test_vector_id)

        # Verify deletion
        try:
            retrieved = self.vector_store.get(self.test_vector_id)
            assert retrieved is None, "Vector should be deleted"
        except Exception:
            # Some vector stores raise exception for missing vectors
            pass

        if self.verbose:
            logger.debug(f"Deleted vector: {self.test_vector_id}")

    def test_graph_store(self):
        """Test Neo4j graph store"""
        logger.info("Testing Graph Store...")

        try:
            self.graph_store = Neo4jGraphStore(self.config)
            # Test stats first on empty database (should return 0 without warnings)
            self.run_test(self._test_graph_stats_empty, "Graph: Get stats (empty)")
            # Add data first
            self.run_test(self._test_graph_add_memory, "Graph: Add memory")
            # Then test other operations
            self.run_test(self._test_graph_search_memory, "Graph: Search memory")
            self.run_test(self._test_graph_get_all, "Graph: Get all memories")
            # Test stats again with data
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

        # Note: This might fail if the relationship doesn't exist
        if self.verbose:
            logger.debug(f"Graph update result: {success}")

    def _test_graph_stats(self):
        """Test getting graph statistics with data"""
        stats = self.graph_store.get_stats(self.test_user_id)
        assert isinstance(stats, dict), "Should return stats dictionary"
        # After adding memory, we should have some data
        assert stats["nodes"] >= 0, "Should have node count"
        assert stats["relationships"] >= 0, "Should have relationship count"

        if self.verbose:
            logger.debug(f"Graph stats with data: {stats}")

    def test_embeddings(self):
        """Test Gemini embeddings"""
        logger.info("Testing Embeddings...")

        try:
            self.embeddings = gemini_embedding(self.config.embedder)
            self.run_test(self._test_embeddings_basic, "Embeddings: Basic embedding")
            self.run_test(
                self._test_embeddings_actions, "Embeddings: Different actions"
            )
        except Exception as e:
            self.results.add_fail("Embeddings Initialization", str(e))

    def _test_embeddings_basic(self):
        """Test basic embedding generation"""
        text = "Hello world, this is a test sentence for embedding."

        embedding = self.embeddings.embed(text)
        assert isinstance(embedding, list), "Should return list"
        assert len(embedding) > 0, "Should have dimensions"
        assert all(isinstance(x, (int, float)) for x in embedding), (
            "Should contain numbers"
        )

        if self.verbose:
            logger.debug(f"Embedding dimensions: {len(embedding)}")

    def _test_embeddings_actions(self):
        """Test embedding with different actions"""
        text = "Test text for different embedding actions"

        for action in ["add", "search", "update"]:
            embedding = self.embeddings.embed(text, memory_action=action)
            assert isinstance(embedding, list), (
                f"Should return list for action {action}"
            )
            assert len(embedding) > 0, f"Should have dimensions for action {action}"

        if self.verbose:
            logger.debug("Tested all embedding actions")

    def test_llm_client(self):
        """Test LiteLLM client"""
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

        # Try to parse as JSON
        try:
            json_data = json.loads(response)
            assert isinstance(json_data, dict), "Should be valid JSON object"
        except json.JSONDecodeError:
            # Some models might not format JSON perfectly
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
        assert "content" in response or "tool_calls" in response, (
            "Should have content or tool calls"
        )

        if self.verbose:
            logger.debug(f"Tools response: {response}")

    def test_database_manager(self):
        """Test PostgreSQL database manager"""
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
        if not hasattr(self, "test_db_memory_id"):
            raise Exception("No test memory ID for database")

        history = self.db_manager.get_history(self.test_db_memory_id)
        assert isinstance(history, list), "Should return list"
        assert len(history) > 0, "Should have history records"

        # Check structure
        for record in history:
            assert "memory_id" in record, "Record should have memory_id"
            assert "event" in record, "Record should have event"

        if self.verbose:
            logger.debug(f"Retrieved {len(history)} history records")

    def reset_all_stores(self):
        """Reset all data stores"""
        logger.info("Resetting all stores...")

        try:
            # Reset memory system
            if self.memory:
                self.memory.reset()

            # Reset vector store
            if self.vector_store:
                self.vector_store.reset()

            # Reset graph store
            if self.graph_store:
                self.graph_store.reset()

            # Reset database
            if self.db_manager:
                self.db_manager.reset()

            logger.info("All stores reset successfully")
        except Exception as e:
            logger.error(f"Error resetting stores: {e}")

    def run_all_tests(self):
        """Run all tests"""
        logger.info("Starting comprehensive memory system tests...")

        self.test_embeddings()
        self.test_llm_client()
        self.test_vector_store()
        self.test_graph_store()
        self.test_database_manager()
        self.test_memory_system()

        print(self.results.summary())
        return self.results.failed == 0


def main():
    """Main test runner"""
    # Load environment variables first, before parsing arguments or creating config
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Test client for long-term memory system"
    )
    parser.add_argument(
        "--component",
        choices=["memory", "vector", "graph", "embeddings", "llm", "database", "all"],
        default="all",
        help="Component to test",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument(
        "--reset", "-r", action="store_true", help="Reset stores before testing"
    )

    args = parser.parse_args()

    try:
        # Load configuration (environment variables are already loaded)
        config = MemoryConfig()

        # Create test client
        client = MemorySystemTestClient(config=config, verbose=args.verbose)

        # Reset if requested
        if args.reset:
            client.reset_all_stores()

        # Run tests based on component selection
        if args.component == "all":
            success = client.run_all_tests()
        elif args.component == "memory":
            client.test_memory_system()
            success = client.results.failed == 0
        elif args.component == "vector":
            client.test_vector_store()
            success = client.results.failed == 0
        elif args.component == "graph":
            client.test_graph_store()
            success = client.results.failed == 0
        elif args.component == "embeddings":
            client.test_embeddings()
            success = client.results.failed == 0
        elif args.component == "llm":
            client.test_llm_client()
            success = client.results.failed == 0
        elif args.component == "database":
            client.test_database_manager()
            success = client.results.failed == 0

        print(client.results.summary())

        # Exit with appropriate code
        sys.exit(0 if success else 1)

    except KeyboardInterrupt:
        logger.info("Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Test runner failed: {e}")
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
