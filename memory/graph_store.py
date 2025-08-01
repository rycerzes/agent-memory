# Source code reference: https://github.com/mem0ai/mem0/tree/0412e62cb116ea1e411da4ebcb14ac9d3112598f/mem0/graphs

import os
import logging
from typing import Dict, List
from neo4j import GraphDatabase
from rank_bm25 import BM25Okapi


from .embeddings import gemini_embedding
from .llm_client import litellm_client
from .tools import (
    EXTRACT_ENTITIES_TOOL,
    RELATIONS_TOOL,
)
from .utils import format_entities

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "pass")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

logger = logging.getLogger(__name__)

EXTRACT_ENTITIES_PROMPT = """You are a smart assistant who understands entities and their types in a given text. 
If user message contains self reference such as 'I', 'me', 'my' etc. then use {user_id} as the source entity. 
Extract all the entities from the text. ***DO NOT*** answer the question itself if the given text is a question."""

EXTRACT_RELATIONS_PROMPT = """You are a smart assistant who understands the relationships between entities in a given text.
Based on the provided list of entities and the text, establish relationships between them.
Use the user_id {user_id} when the text contains self-references like 'I', 'me', 'my', etc.

Guidelines:
1. Focus on meaningful relationships that provide valuable context
2. Use clear, descriptive relationship names
3. Ensure relationships are bidirectional when appropriate
4. Avoid creating redundant or trivial relationships"""

DELETE_ENTITIES_PROMPT = """You are a smart assistant who can identify which relationships should be deleted or updated based on new information.
Given the existing relationships and new information, determine which relationships are outdated or contradicted by the new information.

Current relationships:
{existing_relationships}

New information:
{new_information}

User ID: {user_id}

Identify relationships that should be deleted because they are:
1. Contradicted by new information
2. Outdated or no longer accurate
3. Replaced by more specific information"""


class Neo4jGraphStore:
    """Neo4j graph store client for storing and retrieving graph-based memories."""

    def __init__(self, config=None):
        """Initialize the Neo4j graph store.

        Args:
            config: Optional config object with Neo4j connection parameters
        """
        # Set connection parameters
        if (
            config
            and hasattr(config, "graph_store")
            and hasattr(config.graph_store, "config")
        ):
            graph_config = config.graph_store.config
            self.uri = getattr(graph_config, "url", NEO4J_URI)
            self.username = getattr(graph_config, "username", NEO4J_USERNAME)
            self.password = getattr(graph_config, "password", NEO4J_PASSWORD)
            self.database = getattr(graph_config, "database", NEO4J_DATABASE)
            self.base_label = getattr(graph_config, "base_label", True)
        else:
            self.uri = NEO4J_URI
            self.username = NEO4J_USERNAME
            self.password = NEO4J_PASSWORD
            self.database = NEO4J_DATABASE
            self.base_label = True

        # Initialize Neo4j driver
        try:
            self.driver = GraphDatabase.driver(
                self.uri, auth=(self.username, self.password)
            )
            # Test connection
            with self.driver.session(database=self.database) as session:
                session.run("RETURN 1")
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Neo4j: {e}")

        # Initialize embedding model and LLM
        self.embedding_model = gemini_embedding(config)
        if config and hasattr(config, "llm"):
            self.llm = litellm_client(config.llm)

        # Set node label based on configuration
        self.node_label = "__Entity__" if self.base_label else ""

        # Default similarity threshold
        self.threshold = 0.7

    def close(self):
        """Close the Neo4j driver connection."""
        if self.driver:
            self.driver.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def _run_query(self, query: str, parameters: Dict = None) -> List[Dict]:
        """Execute a Cypher query and return results.

        Args:
            query: Cypher query string
            parameters: Query parameters

        Returns:
            List of result records as dictionaries
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run(query, parameters or {})
                return [record.data() for record in result]
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            logger.error(f"Query: {query}")
            logger.error(f"Parameters: {parameters}")
            raise

    def _calculate_cosine_similarity(
        self, embedding1: List[float], embedding2: List[float]
    ) -> float:
        """Calculate cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Cosine similarity score between 0 and 1
        """
        try:
            import math

            # Ensure both embeddings have the same length
            if len(embedding1) != len(embedding2):
                return 0.0

            # Calculate dot product
            dot_product = sum(a * b for a, b in zip(embedding1, embedding2))

            # Calculate magnitudes
            magnitude1 = math.sqrt(sum(a * a for a in embedding1))
            magnitude2 = math.sqrt(sum(a * a for a in embedding2))

            # Avoid division by zero
            if magnitude1 == 0.0 or magnitude2 == 0.0:
                return 0.0

            # Calculate cosine similarity
            cosine_sim = dot_product / (magnitude1 * magnitude2)

            # Ensure result is between 0 and 1
            return max(0.0, min(1.0, cosine_sim))

        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0

    def _extract_entities_from_text(self, text: str, user_id: str) -> Dict[str, str]:
        """Extract entities and their types from text.

        Args:
            text: Input text to extract entities from
            user_id: User ID for context

        Returns:
            Dictionary mapping entity names to their types
        """
        system_prompt = EXTRACT_ENTITIES_PROMPT.format(user_id=user_id)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ]

        try:
            response = self.llm.generate_response(
                messages=messages, tools=[EXTRACT_ENTITIES_TOOL]
            )

            entity_type_map = {}
            # Check if response is a dictionary and has tool_calls
            if isinstance(response, dict) and response.get("tool_calls"):
                for tool_call in response["tool_calls"]:
                    if tool_call["name"] == "extract_entities":
                        # Ensure arguments is a dictionary
                        arguments = tool_call["arguments"]
                        if isinstance(arguments, str):
                            import json

                            try:
                                arguments = json.loads(arguments)
                            except json.JSONDecodeError:
                                logger.error(
                                    f"Failed to parse arguments as JSON: {arguments}"
                                )
                                continue

                        if isinstance(arguments, dict) and "entities" in arguments:
                            for item in arguments["entities"]:
                                if (
                                    isinstance(item, dict)
                                    and "entity" in item
                                    and "entity_type" in item
                                ):
                                    entity_type_map[item["entity"]] = item[
                                        "entity_type"
                                    ]

            # Normalize entity names and types
            normalized_map = {}
            for entity, entity_type in entity_type_map.items():
                normalized_entity = entity.lower().replace(" ", "_")
                normalized_type = entity_type.lower().replace(" ", "_")
                normalized_map[normalized_entity] = normalized_type

            return normalized_map

        except Exception as e:
            logger.error(f"Error extracting entities: {e}")
            return {}

    def _establish_relations_from_text(
        self, text: str, user_id: str, entity_type_map: Dict[str, str]
    ) -> List[Dict]:
        """Establish relationships between entities from text.

        Args:
            text: Input text
            user_id: User ID for context
            entity_type_map: Mapping of entities to their types

        Returns:
            List of relationship dictionaries
        """
        system_prompt = EXTRACT_RELATIONS_PROMPT.format(user_id=user_id)

        user_content = (
            f"List of entities: {list(entity_type_map.keys())}.\n\nText: {text}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        try:
            response = self.llm.generate_response(
                messages=messages, tools=[RELATIONS_TOOL]
            )

            relations = []
            # Check if response is a dictionary and has tool_calls
            if isinstance(response, dict) and response.get("tool_calls"):
                for tool_call in response["tool_calls"]:
                    if tool_call["name"] == "establish_relationships":
                        # Ensure arguments is a dictionary
                        arguments = tool_call["arguments"]
                        if isinstance(arguments, str):
                            import json

                            try:
                                arguments = json.loads(arguments)
                            except json.JSONDecodeError:
                                logger.error(
                                    f"Failed to parse arguments as JSON: {arguments}"
                                )
                                continue

                        if isinstance(arguments, dict) and "entities" in arguments:
                            relations = arguments["entities"]

            # Normalize relationship data
            normalized_relations = []
            for relation in relations:
                normalized_relations.append(
                    {
                        "source": relation["source"].lower().replace(" ", "_"),
                        "relationship": relation["relationship"]
                        .lower()
                        .replace(" ", "_"),
                        "destination": relation["destination"]
                        .lower()
                        .replace(" ", "_"),
                    }
                )

            return normalized_relations

        except Exception as e:
            logger.error(f"Error establishing relations: {e}")
            return []

    def _search_similar_nodes(
        self, node_name: str, user_id: str, threshold: float = 0.9
    ) -> List[Dict]:
        """Search for nodes similar to the given node name using embeddings.

        Args:
            node_name: Name of the node to search for
            user_id: User ID for filtering
            threshold: Similarity threshold

        Returns:
            List of similar nodes with their similarity scores
        """
        try:
            # Get embedding for the node name
            query_embedding = self.embedding_model.embed(node_name)

            # First try exact name match
            label_filter = f":{self.node_label}" if self.node_label else ""
            exact_query = f"""
            MATCH (n{label_filter})
            WHERE n.user_id = $user_id AND n.name = $node_name
            RETURN id(n) as node_id, n.name as name, n.embedding as embedding, 1.0 as similarity
            """

            exact_parameters = {"user_id": user_id, "node_name": node_name}
            exact_results = self._run_query(exact_query, exact_parameters)

            if exact_results:
                return exact_results

            # If no exact match, use embedding similarity search
            # Get all nodes for this user and compute similarity
            all_nodes_query = f"""
            MATCH (n{label_filter})
            WHERE n.user_id = $user_id AND n.embedding IS NOT NULL
            RETURN id(n) as node_id, n.name as name, n.embedding as embedding
            """

            all_nodes = self._run_query(all_nodes_query, {"user_id": user_id})

            similar_nodes = []
            for node in all_nodes:
                if node["embedding"]:
                    # Calculate cosine similarity
                    similarity = self._calculate_cosine_similarity(
                        query_embedding, node["embedding"]
                    )
                    if similarity >= threshold:
                        similar_nodes.append(
                            {
                                "node_id": node["node_id"],
                                "name": node["name"],
                                "embedding": node["embedding"],
                                "similarity": similarity,
                            }
                        )

            # Sort by similarity descending
            similar_nodes.sort(key=lambda x: x["similarity"], reverse=True)
            return similar_nodes[:5]  # Return top 5 similar nodes

        except Exception as e:
            logger.error(f"Error searching similar nodes: {e}")
            return []

    def add_memory(self, text: str, user_id: str) -> Dict:
        """Add new memory from text to the graph.

        Args:
            text: Input text containing information to store
            user_id: User ID for the memory

        Returns:
            Dictionary containing added and deleted entities
        """
        try:
            # Extract entities and their types
            entity_type_map = self._extract_entities_from_text(text, user_id)

            if not entity_type_map:
                logger.info("No entities extracted from text")
                return {"added_entities": [], "deleted_entities": []}

            # Establish relationships between entities
            relations_to_add = self._establish_relations_from_text(
                text, user_id, entity_type_map
            )

            # Search for existing similar relationships
            existing_relations = self._search_existing_relations(
                list(entity_type_map.keys()), user_id
            )

            # Determine which relationships to delete (outdated ones)
            relations_to_delete = self._get_relations_to_delete(
                existing_relations, text, user_id
            )

            # Delete outdated relationships
            deleted_entities = self._delete_relations(relations_to_delete, user_id)

            # Add new relationships
            added_entities = self._add_relations(
                relations_to_add, user_id, entity_type_map
            )

            return {
                "added_entities": added_entities,
                "deleted_entities": deleted_entities,
            }

        except Exception as e:
            logger.error(f"Error adding memory: {e}")
            return {"added_entities": [], "deleted_entities": []}

    def _search_existing_relations(
        self, entities: List[str], user_id: str, limit: int = 100
    ) -> List[Dict]:
        """Search for existing relationships involving the given entities.

        Args:
            entities: List of entity names to search for
            user_id: User ID for filtering
            limit: Maximum number of results

        Returns:
            List of existing relationships
        """
        if not entities:
            return []

        label_filter = f":{self.node_label}" if self.node_label else ""

        query = f"""
        MATCH (n{label_filter})-[r]->(m{label_filter})
        WHERE n.user_id = $user_id AND m.user_id = $user_id
        AND (n.name IN $entities OR m.name IN $entities)
        RETURN n.name as source, type(r) as relationship, m.name as destination
        LIMIT $limit
        """

        parameters = {"user_id": user_id, "entities": entities, "limit": limit}

        return self._run_query(query, parameters)

    def _get_relations_to_delete(
        self, existing_relations: List[Dict], new_text: str, user_id: str
    ) -> List[Dict]:
        """Determine which existing relationships should be deleted based on new information.

        Args:
            existing_relations: List of existing relationships
            new_text: New text that might contradict existing relationships
            user_id: User ID for context

        Returns:
            List of relationships to delete
        """
        if not existing_relations:
            return []

        try:
            existing_relationships_str = format_entities(existing_relations)
            system_prompt = DELETE_ENTITIES_PROMPT.format(
                existing_relationships=existing_relationships_str,
                new_information=new_text,
                user_id=user_id,
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"New information: {new_text}"},
            ]

            response = self.llm.generate_response(
                messages=messages,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "delete_graph_memory",
                            "description": "Delete outdated graph relationships",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "source": {"type": "string"},
                                    "destination": {"type": "string"},
                                    "relationship": {"type": "string"},
                                },
                                "required": ["source", "destination", "relationship"],
                            },
                        },
                    }
                ],
            )

            to_delete = []
            # Check if response is a dictionary and has tool_calls
            if isinstance(response, dict) and response.get("tool_calls"):
                for tool_call in response["tool_calls"]:
                    if tool_call["name"] == "delete_graph_memory":
                        # Ensure arguments is a dictionary
                        arguments = tool_call["arguments"]
                        if isinstance(arguments, str):
                            import json

                            try:
                                arguments = json.loads(arguments)
                            except json.JSONDecodeError:
                                logger.error(
                                    f"Failed to parse arguments as JSON: {arguments}"
                                )
                                continue

                        if isinstance(arguments, dict):
                            to_delete.append(
                                {
                                    "source": arguments["source"]
                                    .lower()
                                    .replace(" ", "_"),
                                    "destination": arguments["destination"]
                                    .lower()
                                    .replace(" ", "_"),
                                    "relationship": arguments["relationship"]
                                    .lower()
                                    .replace(" ", "_"),
                                }
                            )

            return to_delete

        except Exception as e:
            logger.error(f"Error determining relations to delete: {e}")
            return []

    def _delete_relations(
        self, relations_to_delete: List[Dict], user_id: str
    ) -> List[Dict]:
        """Delete specified relationships from the graph.

        Args:
            relations_to_delete: List of relationships to delete
            user_id: User ID for filtering

        Returns:
            List of deleted relationships
        """
        deleted = []

        for relation in relations_to_delete:
            try:
                label_filter = f":{self.node_label}" if self.node_label else ""

                query = f"""
                MATCH (n{label_filter} {{name: $source, user_id: $user_id}})
                -[r:{relation["relationship"]}]->
                (m{label_filter} {{name: $destination, user_id: $user_id}})
                DELETE r
                RETURN n.name as source, type(r) as relationship, m.name as destination
                """

                parameters = {
                    "source": relation["source"],
                    "destination": relation["destination"],
                    "user_id": user_id,
                }

                result = self._run_query(query, parameters)
                deleted.extend(result)

            except Exception as e:
                logger.error(f"Error deleting relation {relation}: {e}")

        return deleted

    def _add_relations(
        self,
        relations_to_add: List[Dict],
        user_id: str,
        entity_type_map: Dict[str, str],
    ) -> List[Dict]:
        """Add new relationships to the graph.

        Args:
            relations_to_add: List of relationships to add
            user_id: User ID for the relationships
            entity_type_map: Mapping of entities to their types

        Returns:
            List of added relationships
        """
        added = []

        for relation in relations_to_add:
            try:
                source = relation["source"]
                destination = relation["destination"]
                relationship = relation["relationship"]

                # Get entity types
                source_type = entity_type_map.get(source, "unknown")
                destination_type = entity_type_map.get(destination, "unknown")

                # Get embeddings for similarity search
                source_embedding = self.embedding_model.embed(source)
                dest_embedding = self.embedding_model.embed(destination)

                # Check for existing similar nodes
                source_similar = self._search_similar_nodes(
                    source, user_id, threshold=0.85
                )
                dest_similar = self._search_similar_nodes(
                    destination, user_id, threshold=0.85
                )

                label_filter = f":{self.node_label}" if self.node_label else ""
                source_label = label_filter if self.node_label else f":{source_type}"
                dest_label = label_filter if self.node_label else f":{destination_type}"

                # Determine the query based on existing similar nodes
                if source_similar and dest_similar:
                    # Both nodes exist, just create relationship
                    query = f"""
                    MATCH (n) WHERE id(n) = $source_id
                    MATCH (m) WHERE id(m) = $dest_id
                    SET n.mentions = coalesce(n.mentions, 0) + 1,
                        m.mentions = coalesce(m.mentions, 0) + 1
                    MERGE (n)-[r:{relationship}]->(m)
                    ON CREATE SET r.created = timestamp(), r.mentions = 1
                    ON MATCH SET r.mentions = coalesce(r.mentions, 0) + 1
                    RETURN n.name as source, type(r) as relationship, m.name as destination
                    """
                    parameters = {
                        "source_id": source_similar[0]["node_id"],
                        "dest_id": dest_similar[0]["node_id"],
                        "user_id": user_id,
                    }
                elif source_similar and not dest_similar:
                    # Source exists, create destination
                    query = f"""
                    MATCH (n) WHERE id(n) = $source_id
                    SET n.mentions = coalesce(n.mentions, 0) + 1
                    WITH n
                    MERGE (m{dest_label} {{name: $destination, user_id: $user_id}})
                    ON CREATE SET m.created = timestamp(), m.mentions = 1, m.type = $destination_type, m.embedding = $dest_embedding
                    ON MATCH SET m.mentions = coalesce(m.mentions, 0) + 1
                    WITH n, m
                    MERGE (n)-[r:{relationship}]->(m)
                    ON CREATE SET r.created = timestamp(), r.mentions = 1
                    ON MATCH SET r.mentions = coalesce(r.mentions, 0) + 1
                    RETURN n.name as source, type(r) as relationship, m.name as destination
                    """
                    parameters = {
                        "source_id": source_similar[0]["node_id"],
                        "destination": destination,
                        "destination_type": destination_type,
                        "dest_embedding": dest_embedding,
                        "user_id": user_id,
                    }
                elif not source_similar and dest_similar:
                    # Destination exists, create source
                    query = f"""
                    MATCH (m) WHERE id(m) = $dest_id
                    SET m.mentions = coalesce(m.mentions, 0) + 1
                    WITH m
                    MERGE (n{source_label} {{name: $source, user_id: $user_id}})
                    ON CREATE SET n.created = timestamp(), n.mentions = 1, n.type = $source_type, n.embedding = $source_embedding
                    ON MATCH SET n.mentions = coalesce(n.mentions, 0) + 1
                    WITH n, m
                    MERGE (n)-[r:{relationship}]->(m)
                    ON CREATE SET r.created = timestamp(), r.mentions = 1
                    ON MATCH SET r.mentions = coalesce(r.mentions, 0) + 1
                    RETURN n.name as source, type(r) as relationship, m.name as destination
                    """
                    parameters = {
                        "dest_id": dest_similar[0]["node_id"],
                        "source": source,
                        "source_type": source_type,
                        "source_embedding": source_embedding,
                        "user_id": user_id,
                    }
                else:
                    # Neither node exists, create both
                    query = f"""
                    MERGE (n{source_label} {{name: $source, user_id: $user_id}})
                    ON CREATE SET n.created = timestamp(), n.mentions = 1, n.type = $source_type, n.embedding = $source_embedding
                    ON MATCH SET n.mentions = coalesce(n.mentions, 0) + 1
                    WITH n
                    MERGE (m{dest_label} {{name: $destination, user_id: $user_id}})
                    ON CREATE SET m.created = timestamp(), m.mentions = 1, m.type = $destination_type, m.embedding = $dest_embedding
                    ON MATCH SET m.mentions = coalesce(m.mentions, 0) + 1
                    WITH n, m
                    MERGE (n)-[r:{relationship}]->(m)
                    ON CREATE SET r.created = timestamp(), r.mentions = 1
                    ON MATCH SET r.mentions = coalesce(r.mentions, 0) + 1
                    RETURN n.name as source, type(r) as relationship, m.name as destination
                    """
                    parameters = {
                        "source": source,
                        "destination": destination,
                        "source_type": source_type,
                        "destination_type": destination_type,
                        "source_embedding": source_embedding,
                        "dest_embedding": dest_embedding,
                        "user_id": user_id,
                    }

                result = self._run_query(query, parameters)
                added.extend(result)

            except Exception as e:
                logger.error(f"Error adding relation {relation}: {e}")

        return added

    def search_memory(self, query: str, user_id: str, limit: int = 5) -> List[Dict]:
        """Search for memories related to the query.

        Args:
            query: Search query
            user_id: User ID for filtering
            limit: Maximum number of results

        Returns:
            List of related memories
        """
        try:
            # Extract entities from the query
            entity_type_map = self._extract_entities_from_text(query, user_id)

            if not entity_type_map:
                return []

            # Search for relationships involving these entities
            search_results = self._search_existing_relations(
                list(entity_type_map.keys()), user_id, limit * 2
            )

            if not search_results:
                return []

            # Use BM25 for ranking results
            search_sequences = [
                [item["source"], item["relationship"], item["destination"]]
                for item in search_results
            ]

            bm25 = BM25Okapi(search_sequences)
            tokenized_query = query.split(" ")
            reranked_results = bm25.get_top_n(
                tokenized_query, search_sequences, n=limit
            )

            # Format results
            formatted_results = []
            for item in reranked_results:
                formatted_results.append(
                    {"source": item[0], "relationship": item[1], "destination": item[2]}
                )

            return formatted_results

        except Exception as e:
            logger.error(f"Error searching memory: {e}")
            return []

    def get_all_memories(self, user_id: str, limit: int = 100) -> List[Dict]:
        """Get all memories for a user.

        Args:
            user_id: User ID to filter by
            limit: Maximum number of results

        Returns:
            List of all user's memories
        """
        try:
            label_filter = f":{self.node_label}" if self.node_label else ""

            query = f"""
            MATCH (n{label_filter} {{user_id: $user_id}})-[r]->(m{label_filter} {{user_id: $user_id}})
            RETURN n.name as source, type(r) as relationship, m.name as destination
            ORDER BY r.created DESC
            LIMIT $limit
            """

            parameters = {"user_id": user_id, "limit": limit}

            return self._run_query(query, parameters)

        except Exception as e:
            logger.error(f"Error getting all memories: {e}")
            return []

    def delete_all_memories(self, user_id: str) -> bool:
        """Delete all memories for a user.

        Args:
            user_id: User ID to delete memories for

        Returns:
            True if successful, False otherwise
        """
        try:
            label_filter = f":{self.node_label}" if self.node_label else ""

            query = f"""
            MATCH (n{label_filter} {{user_id: $user_id}})
            DETACH DELETE n
            """

            parameters = {"user_id": user_id}
            self._run_query(query, parameters)
            return True

        except Exception as e:
            logger.error(f"Error deleting all memories: {e}")
            return False

    def update_memory(
        self,
        source: str,
        destination: str,
        old_relationship: str,
        new_relationship: str,
        user_id: str,
    ) -> bool:
        """Update an existing relationship.

        Args:
            source: Source node name
            destination: Destination node name
            old_relationship: Current relationship type
            new_relationship: New relationship type
            user_id: User ID for filtering

        Returns:
            True if successful, False otherwise
        """
        try:
            label_filter = f":{self.node_label}" if self.node_label else ""

            # Delete old relationship and create new one
            query = f"""
            MATCH (n{label_filter} {{name: $source, user_id: $user_id}})
            -[r:{old_relationship}]->
            (m{label_filter} {{name: $destination, user_id: $user_id}})
            DELETE r
            WITH n, m
            CREATE (n)-[new_r:{new_relationship}]->(m)
            SET new_r.created = timestamp(), new_r.mentions = 1
            RETURN n.name as source, type(new_r) as relationship, m.name as destination
            """

            parameters = {
                "source": source,
                "destination": destination,
                "user_id": user_id,
            }

            result = self._run_query(query, parameters)
            return len(result) > 0

        except Exception as e:
            logger.error(f"Error updating memory: {e}")
            return False

    def reset(self) -> bool:
        """Reset the entire graph database (delete all data).

        Returns:
            True if successful, False otherwise
        """
        try:
            query = "MATCH (n) DETACH DELETE n"
            self._run_query(query)
            return True

        except Exception as e:
            logger.error(f"Error resetting graph: {e}")
            return False

    def get_stats(self, user_id: str = None) -> Dict:
        """Get statistics about the graph.

        Args:
            user_id: Optional user ID to filter by

        Returns:
            Dictionary with graph statistics
        """
        try:
            if user_id:
                # First check if we have any nodes with the user_id to avoid warnings
                check_query = (
                    "MATCH (n) WHERE n.user_id = $user_id RETURN count(n) as count"
                )
                check_result = self._run_query(check_query, {"user_id": user_id})

                if check_result[0]["count"] == 0:
                    # No nodes found for this user, return zero stats without warnings
                    return {"nodes": 0, "relationships": 0, "user_id": user_id}

                # We have nodes, so use the specific label/property queries
                label_filter = f":{self.node_label}" if self.node_label else ""
                node_query = f"MATCH (n{label_filter} {{user_id: $user_id}}) RETURN count(n) as count"
                rel_query = f"MATCH (n{label_filter} {{user_id: $user_id}})-[r]->() RETURN count(r) as count"
                parameters = {"user_id": user_id}
            else:
                # Check if database has any nodes at all
                check_query = "MATCH (n) RETURN count(n) as count LIMIT 1"
                check_result = self._run_query(check_query, {})

                if check_result[0]["count"] == 0:
                    # Empty database, return zero stats
                    return {"nodes": 0, "relationships": 0, "user_id": user_id}

                node_query = "MATCH (n) RETURN count(n) as count"
                rel_query = "MATCH ()-[r]->() RETURN count(r) as count"
                parameters = {}

            node_count = self._run_query(node_query, parameters)[0]["count"]
            rel_count = self._run_query(rel_query, parameters)[0]["count"]

            return {"nodes": node_count, "relationships": rel_count, "user_id": user_id}

        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {"nodes": 0, "relationships": 0, "user_id": user_id}
