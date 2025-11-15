"""
Entity Memory Implementation
Tracks entities (people, tools, topics) and their relationships
"""
import sqlite3
import json
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from pathlib import Path
import re


class EntityMemory:
    """
    Entity memory system for tracking entities and relationships
    """

    def __init__(self, db_path: str = "data/entities.db", max_entities: int = 1000):
        """
        Initialize entity memory

        Args:
            db_path: Path to SQLite database
            max_entities: Maximum number of entities to track
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_entities = max_entities

        self._init_database()

    def _init_database(self):
        """Initialize database schema"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Entities table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                entity_type TEXT NOT NULL,
                description TEXT,
                attributes TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                mention_count INTEGER DEFAULT 1
            )
        """)

        # Relations table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS relations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_entity_id INTEGER NOT NULL,
                target_entity_id INTEGER NOT NULL,
                relation_type TEXT NOT NULL,
                description TEXT,
                created_at TEXT NOT NULL,
                strength REAL DEFAULT 1.0,
                FOREIGN KEY (source_entity_id) REFERENCES entities(id),
                FOREIGN KEY (target_entity_id) REFERENCES entities(id),
                UNIQUE(source_entity_id, target_entity_id, relation_type)
            )
        """)

        # Indices
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_entity_name ON entities(name)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_entity_type ON entities(entity_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_relation_source ON relations(source_entity_id)")

        conn.commit()
        conn.close()

    def add_entity(
        self,
        name: str,
        entity_type: str,
        description: str = None,
        attributes: Dict = None
    ) -> int:
        """
        Add or update an entity

        Args:
            name: Entity name
            entity_type: Type (person, tool, topic, concept, etc.)
            description: Optional description
            attributes: Optional attributes dictionary

        Returns:
            Entity ID
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        now = datetime.now().isoformat()

        try:
            cursor.execute("""
                INSERT INTO entities (name, entity_type, description, attributes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    entity_type = excluded.entity_type,
                    description = COALESCE(excluded.description, description),
                    attributes = excluded.attributes,
                    updated_at = excluded.updated_at,
                    mention_count = mention_count + 1
            """, (
                name,
                entity_type,
                description,
                json.dumps(attributes) if attributes else None,
                now,
                now
            ))

            conn.commit()

            # Get the entity ID
            cursor.execute("SELECT id FROM entities WHERE name = ?", (name,))
            entity_id = cursor.fetchone()[0]

            return entity_id

        finally:
            conn.close()

    def add_relation(
        self,
        source_name: str,
        target_name: str,
        relation_type: str,
        description: str = None,
        strength: float = 1.0
    ) -> bool:
        """
        Add a relation between entities

        Args:
            source_name: Source entity name
            target_name: Target entity name
            relation_type: Type of relation (uses, related_to, part_of, etc.)
            description: Optional description
            strength: Relation strength (0-1)

        Returns:
            True if successful
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            # Get entity IDs
            cursor.execute("SELECT id FROM entities WHERE name = ?", (source_name,))
            source_result = cursor.fetchone()
            if not source_result:
                return False

            cursor.execute("SELECT id FROM entities WHERE name = ?", (target_name,))
            target_result = cursor.fetchone()
            if not target_result:
                return False

            source_id = source_result[0]
            target_id = target_result[0]

            # Add relation
            cursor.execute("""
                INSERT INTO relations (source_entity_id, target_entity_id, relation_type, description, created_at, strength)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_entity_id, target_entity_id, relation_type) DO UPDATE SET
                    description = COALESCE(excluded.description, description),
                    strength = (strength + excluded.strength) / 2.0
            """, (source_id, target_id, relation_type, description, datetime.now().isoformat(), strength))

            conn.commit()
            return True

        except Exception as e:
            print(f"Error adding relation: {e}")
            return False
        finally:
            conn.close()

    def get_entity(self, name: str) -> Optional[Dict]:
        """Get entity by name"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM entities WHERE name = ?", (name,))
        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return {
            "id": row[0],
            "name": row[1],
            "entity_type": row[2],
            "description": row[3],
            "attributes": json.loads(row[4]) if row[4] else {},
            "created_at": row[5],
            "updated_at": row[6],
            "mention_count": row[7]
        }

    def get_entities_by_type(self, entity_type: str, limit: int = 100) -> List[Dict]:
        """Get all entities of a specific type"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM entities
            WHERE entity_type = ?
            ORDER BY mention_count DESC
            LIMIT ?
        """, (entity_type, limit))

        rows = cursor.fetchall()
        conn.close()

        entities = []
        for row in rows:
            entities.append({
                "id": row[0],
                "name": row[1],
                "entity_type": row[2],
                "description": row[3],
                "attributes": json.loads(row[4]) if row[4] else {},
                "created_at": row[5],
                "updated_at": row[6],
                "mention_count": row[7]
            })

        return entities

    def get_relations(self, entity_name: str) -> List[Dict]:
        """Get all relations for an entity"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT r.*, e1.name as source_name, e2.name as target_name
            FROM relations r
            JOIN entities e1 ON r.source_entity_id = e1.id
            JOIN entities e2 ON r.target_entity_id = e2.id
            WHERE e1.name = ? OR e2.name = ?
            ORDER BY r.strength DESC
        """, (entity_name, entity_name))

        rows = cursor.fetchall()
        conn.close()

        relations = []
        for row in rows:
            relations.append({
                "id": row[0],
                "source_entity_id": row[1],
                "target_entity_id": row[2],
                "relation_type": row[3],
                "description": row[4],
                "created_at": row[5],
                "strength": row[6],
                "source_name": row[7],
                "target_name": row[8]
            })

        return relations

    def extract_entities_from_text(self, text: str) -> List[Tuple[str, str]]:
        """
        Simple entity extraction from text
        Returns list of (entity_name, entity_type) tuples

        In production, use NER models like spaCy
        """
        entities = []

        # Simple patterns for academic papers
        patterns = {
            "model": r'\b(GPT-\d+|BERT|Transformer|ResNet|VGG|LSTM|GRU)\b',
            "concept": r'\b(attention mechanism|neural network|deep learning|machine learning|'
                      r'reinforcement learning|supervised learning|unsupervised learning)\b',
            "metric": r'\b(accuracy|precision|recall|F1-score|BLEU|ROUGE|perplexity)\b',
            "dataset": r'\b(ImageNet|COCO|MNIST|WikiText|SQuAD)\b'
        }

        for entity_type, pattern in patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entity_name = match.group(0)
                entities.append((entity_name, entity_type))

        return list(set(entities))  # Remove duplicates

    def process_text(self, text: str, context: str = None) -> List[Dict]:
        """
        Process text to extract and store entities

        Args:
            text: Text to process
            context: Optional context for relation extraction

        Returns:
            List of extracted entities
        """
        extracted = self.extract_entities_from_text(text)
        stored_entities = []

        for entity_name, entity_type in extracted:
            entity_id = self.add_entity(
                name=entity_name,
                entity_type=entity_type,
                description=f"Extracted from text: {text[:100]}..."
            )

            entity = self.get_entity(entity_name)
            if entity:
                stored_entities.append(entity)

        # Simple co-occurrence based relation extraction
        if len(stored_entities) > 1:
            for i in range(len(stored_entities) - 1):
                self.add_relation(
                    source_name=stored_entities[i]["name"],
                    target_name=stored_entities[i + 1]["name"],
                    relation_type="co_occurs_with",
                    strength=0.5
                )

        return stored_entities

    def get_knowledge_graph(self, max_entities: int = 50) -> Dict:
        """
        Get knowledge graph representation

        Returns:
            Dictionary with nodes and edges
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get top entities
        cursor.execute("""
            SELECT * FROM entities
            ORDER BY mention_count DESC
            LIMIT ?
        """, (max_entities,))

        entity_rows = cursor.fetchall()
        entity_ids = [row[0] for row in entity_rows]

        # Get relations between these entities
        if entity_ids:
            placeholders = ','.join('?' * len(entity_ids))
            cursor.execute(f"""
                SELECT r.*, e1.name as source_name, e2.name as target_name
                FROM relations r
                JOIN entities e1 ON r.source_entity_id = e1.id
                JOIN entities e2 ON r.target_entity_id = e2.id
                WHERE r.source_entity_id IN ({placeholders})
                AND r.target_entity_id IN ({placeholders})
            """, entity_ids + entity_ids)

            relation_rows = cursor.fetchall()
        else:
            relation_rows = []

        conn.close()

        # Build graph
        nodes = []
        for row in entity_rows:
            nodes.append({
                "id": row[0],
                "name": row[1],
                "type": row[2],
                "description": row[3],
                "mention_count": row[7]
            })

        edges = []
        for row in relation_rows:
            edges.append({
                "source": row[7],
                "target": row[8],
                "type": row[3],
                "strength": row[6]
            })

        return {"nodes": nodes, "edges": edges}

    def get_stats(self) -> Dict:
        """Get entity memory statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM entities")
        num_entities = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM relations")
        num_relations = cursor.fetchone()[0]

        cursor.execute("SELECT entity_type, COUNT(*) FROM entities GROUP BY entity_type")
        type_counts = dict(cursor.fetchall())

        conn.close()

        return {
            "num_entities": num_entities,
            "num_relations": num_relations,
            "entities_by_type": type_counts
        }


if __name__ == "__main__":
    # Example usage
    em = EntityMemory()

    # Add entities
    em.add_entity("GPT-4", "model", "Large language model by OpenAI")
    em.add_entity("Transformer", "model", "Neural network architecture")
    em.add_entity("attention mechanism", "concept", "Core component of transformers")

    # Add relations
    em.add_relation("GPT-4", "Transformer", "based_on")
    em.add_relation("Transformer", "attention mechanism", "uses")

    # Process text
    text = "GPT-4 uses the Transformer architecture with attention mechanism for deep learning"
    entities = em.process_text(text)

    print("Extracted entities:")
    for entity in entities:
        print(f"  - {entity['name']} ({entity['entity_type']})")

    # Get knowledge graph
    kg = em.get_knowledge_graph()
    print(f"\nKnowledge Graph: {len(kg['nodes'])} nodes, {len(kg['edges'])} edges")

    # Get stats
    print("\nEntity Memory Statistics:")
    print(json.dumps(em.get_stats(), indent=2))
