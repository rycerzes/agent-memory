"""
chat client with persistent memory using the memory system.
"""

import sys
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
import colorama
from colorama import Fore, Style

from memory.memory_system import Memory

load_dotenv()
colorama.init(autoreset=True)


class ChatClient:
    def __init__(self, user_id: Optional[str] = None):
        """Initialize the chat client with memory system."""

        # Generate a unique user_id if not provided
        self.user_id = user_id or f"user_{str(uuid.uuid4())[:8]}"

        # Initialize memory system
        try:
            self.memory = Memory()
            print(Fore.GREEN + "Memory system initialized successfully")
        except Exception as e:
            print(Fore.RED + f"Failed to initialize memory system: {e}")
            print(Fore.RED + "Please check your configuration and dependencies.")
            sys.exit(1)

        # Chat history for current session
        self.current_session_messages: List[Dict[str, Any]] = []

        print(Fore.CYAN + f"Chat client started for user: {self.user_id}")
        print(Fore.CYAN + "Type 'quit', 'exit', or 'q' to end the conversation")
        print(Fore.CYAN + "Type 'memory' to see your stored memories")
        print(
            Fore.CYAN + "Type 'clear' to clear current session (memories are preserved)"
        )
        print(Fore.CYAN + "-" * 50)

    def load_previous_memories(self) -> List[Dict[str, Any]]:
        """Load previous memories for context."""
        try:
            # Get all memories for this user
            memories_result = self.memory.get_all(user_id=self.user_id, limit=10)

            if isinstance(memories_result, dict) and "results" in memories_result:
                memories = memories_result["results"]
            else:
                memories = memories_result if isinstance(memories_result, list) else []

            return memories
        except Exception as e:
            print(Fore.YELLOW + f"Warning: Could not load previous memories: {e}")
            return []

    def search_relevant_memories(
        self, query: str, limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Search for relevant memories based on the current query."""
        try:
            search_result = self.memory.search(
                query=query,
                user_id=self.user_id,
                limit=limit,
                threshold=0.3,  # Minimum similarity threshold
            )

            if isinstance(search_result, dict) and "results" in search_result:
                return search_result["results"]
            else:
                return search_result if isinstance(search_result, list) else []
        except Exception as e:
            print(Fore.YELLOW + f"Warning: Could not search memories: {e}")
            return []

    def add_to_memory(self, messages: List[Dict[str, str]]):
        """Add conversation to memory."""
        try:
            result = self.memory.add(
                messages=messages,
                user_id=self.user_id,
                metadata={
                    "session_id": str(uuid.uuid4()),
                    "timestamp": datetime.now().isoformat(),
                },
            )
            return result
        except Exception as e:
            print(Fore.YELLOW + f"Warning: Could not add to memory: {e}")
            return None

    def generate_response(self, user_input: str) -> str:
        """Generate a response considering previous memories."""

        # Search for relevant memories
        relevant_memories = self.search_relevant_memories(user_input, limit=3)

        # Build context from memories
        memory_context = ""
        if relevant_memories:
            memory_context = "\nRelevant previous context:\n"
            for i, memory in enumerate(relevant_memories, 1):
                memory_text = memory.get("memory", "")
                score = memory.get("score", 0)
                memory_context += f"{i}. {memory_text} (relevance: {score:.2f})\n"

        # Build the conversation messages
        messages = []

        # System prompt with memory context
        system_prompt = f"""You are a helpful and friendly AI assistant. You have access to previous conversations with this user through your memory system.

{memory_context}

Based on the above context and the current conversation, provide helpful and contextually aware responses. If you notice patterns or remember previous topics the user discussed, feel free to reference them naturally."""

        messages.append({"role": "system", "content": system_prompt})

        # Add recent conversation history
        for msg in self.current_session_messages[-6:]:  # Last 6 messages for context
            messages.append(msg)

        # Add current user input
        messages.append({"role": "user", "content": user_input})

        try:
            # Generate response using the memory system's LLM
            response = self.memory.llm.generate_response(messages=messages)
            return response
        except Exception as e:
            return f"Error: Could not generate response - {e}"

    def display_memories(self):
        """Display stored memories for the user."""
        try:
            memories_result = self.memory.get_all(user_id=self.user_id, limit=20)

            if isinstance(memories_result, dict) and "results" in memories_result:
                memories = memories_result["results"]
            else:
                memories = memories_result if isinstance(memories_result, list) else []

            if not memories:
                print(Fore.CYAN + "No memories found.")
                return

            print(Fore.CYAN + f"Your stored memories ({len(memories)} total):")
            print(Fore.CYAN + "-" * 50)

            for i, memory in enumerate(memories, 1):
                memory_text = memory.get("memory", "No content")
                created_at = memory.get("created_at", "Unknown time")
                memory_id = memory.get("id", "Unknown ID")[:8]

                print(Fore.BLUE + f"{i}. [{memory_id}] {memory_text}")
                print(Fore.LIGHTBLACK_EX + f"   Created: {created_at}")
                print()

        except Exception as e:
            print(Fore.RED + f"Error retrieving memories: {e}")

    def run(self):
        """Main chat loop."""

        # Load and display previous memories count
        previous_memories = self.load_previous_memories()
        if previous_memories:
            print(Fore.CYAN + f"Found {len(previous_memories)} previous memories")

        while True:
            try:
                # Get user input
                user_input = input(
                    f"\n{Fore.GREEN}{self.user_id}{Style.RESET_ALL}: "
                ).strip()

                if not user_input:
                    continue

                # Handle special commands
                if user_input.lower() in ["quit", "exit", "q"]:
                    print(Fore.CYAN + "Goodbye! Your memories have been saved.")
                    break
                elif user_input.lower() == "memory":
                    self.display_memories()
                    continue
                elif user_input.lower() == "clear":
                    self.current_session_messages.clear()
                    print(Fore.CYAN + "Current session cleared (memories preserved)")
                    continue

                # Add user message to current session
                user_message = {"role": "user", "content": user_input}
                self.current_session_messages.append(user_message)

                # Generate response
                print(f"{Fore.YELLOW}Assistant{Style.RESET_ALL}: ", end="", flush=True)
                response = self.generate_response(user_input)
                print(response)

                # Add assistant response to current session
                assistant_message = {"role": "assistant", "content": response}
                self.current_session_messages.append(assistant_message)

                # Add the conversation exchange to memory
                conversation_exchange = [user_message, assistant_message]
                self.add_to_memory(conversation_exchange)

            except KeyboardInterrupt:
                print(Fore.CYAN + "\nGoodbye! Your memories have been saved.")
                break
            except Exception as e:
                print(Fore.RED + f"\nError: {e}")
                print(Fore.CYAN + "Type 'quit' to exit or continue chatting...")


def main():
    """Main entry point."""
    print(Fore.CYAN + "Terminal Chat Client with Persistent Memory")
    print(Fore.CYAN + "=" * 50)

    # Check for user_id argument
    user_id = None
    if len(sys.argv) > 1:
        user_id = sys.argv[1]
        print(Fore.CYAN + f"Using provided user ID: {user_id}")

    # Create and run chat client
    try:
        client = ChatClient(user_id=user_id)
        client.run()
    except Exception as e:
        print(Fore.RED + f"Failed to start chat client: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
