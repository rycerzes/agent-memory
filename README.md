# AI Agent Memory System

A memory system for AI agents, designed to store, retrieve, and manage different types of memories. It uses a parallel query architecture, combining the strengths of vector databases for semantic search and graph databases for contextual, relational understanding. This is a prototype project made from scratch to better understand how memory can be implemented for AI agents. Improvements to this would include defining semantic and episodic memory and letting memory be managed via external sources as well. 

![Terminal Chat Client with Persistent Memory](assets/screenshot.png)

## Features

* **Hybrid Storage Backend**: Uses ChromaDB for vector storage, Neo4j for graph-based memories, and PostgreSQL for transactional history and metadata.
* **Parallel Queries**: Executes simultaneous queries against vector and graph stores to retrieve a composite memory from both semantic and relational data.
* **Multiple Memory Types**: Supports semantic, episodic, and procedural memory types.
* **Intelligent Memory Management**: An LLM infers when to add, update, or delete memories based on new information, avoiding redundancy and contradictions.
* **Entity & Relationship Extraction**: Automatically extracts entities and their relationships from unstructured text to build a knowledge graph.
* **Configurable & Extensible**: Configured via environment variables or a Pydantic settings model. The modular design allows easy extension or replacement of components.
* **History Tracking**: Logs all memory operations (add, update, delete) in PostgreSQL for auditability and versioning.

## Architecture

The system is composed of several key components that process and manage memories. It takes unstructured data (like conversation history), processes it, and stores it in the appropriate database.

### High-Level System Architecture

```mermaid
graph TD
    subgraph "Input"
        A[Unstructured Text/Messages]
    end

    subgraph "Memory System Core (memory_system.py)"
        B(Memory Class)
    end

    subgraph "Processing Layer"
        C(LLM Client for Inference)
        D(Embedding Model)
    end

    subgraph "Storage Layer"
        E(Vector Store - ChromaDB)
        F(Graph Store - Neo4j)
        G(Metadata & History - PostgreSQL)
    end

    A --> B
    B --> C
    B --> D

    C -- "Fact Extraction & Update Logic" --> B
    D -- "Embeddings" --> B

    B -- "Parallel Write/Query" --> E
    B -- "Parallel Write/Query" --> F
    B -- "History Logging" --> G
```

### Memory Update and Retrieval Flow

```mermaid
sequenceDiagram
    participant User as User/Client
    participant Memory as Memory System
    participant LLM as LLM Client
    participant VectorDB as Chroma Vector Store
    participant GraphDB as Neo4j Graph Store

    User->>+Memory: add(messages)
    Memory->>+LLM: Extract facts from messages
    LLM-->>-Memory: Return new facts

    Memory->>+VectorDB: Search for memories related to new facts
    VectorDB-->>-Memory: Return existing memories

    Memory->>+LLM: Decide actions (ADD, UPDATE, DELETE) for each fact
    LLM-->>-Memory: Return memory actions

    loop For each action
        alt ADD
            Memory->>VectorDB: Insert new memory
        else UPDATE
            Memory->>VectorDB: Update existing memory
        else DELETE
            Memory->>VectorDB: Delete memory
        end
    end

    Memory->>+GraphDB: Add/Update graph entities from messages
    GraphDB-->>-Memory: Acknowledge update

    Memory-->>-User: Return results of operations
```

## Credits

Inspired & Code References from the following projects on memory:

* [mem0](https://github.com/mem0ai/mem0/)
* [letta](https://github.com/letta-ai/letta)
* [langmem](https://github.com/langchain-ai/langmem)
* [memorizz](https://github.com/RichmondAlake/memorizz/)


<!-- 
- [ ] memory mcp with tools
- [ ] add an api endpoint which uses the memory package with another llm with a system for talking to which would respond with the memory used in a <memory></memory>
- [ ] readme docs 
-->
