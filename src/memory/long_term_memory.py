"""
Long-Term Memory (LTM) Implementation
Persists facts and task outcomes across sessions
"""
import sqlite3
import json
from typing import List, Dict, Optional, Any
from datetime import datetime
from pathlib import Path
import hashlib


class LongTermMemory:
    """
    Long-term memory with SQLite persistence
    Stores facts, task outcomes, and session data
    """

    def __init__(
        self,
        db_path: str = "data/ltm.db",
        min_salience_score: float = 0.5,
        recency_weight: float = 0.3
    ):
        """
        Initialize LTM

        Args:
            db_path: Path to SQLite database
            min_salience_score: Minimum score to save a memory
            recency_weight: Weight for recency in retrieval
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_salience_score = min_salience_score
        self.recency_weight = recency_weight

        self._init_database()

    def _init_database(self):
        """Initialize database schema"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Facts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_key TEXT UNIQUE NOT NULL,
                content TEXT NOT NULL,
                source TEXT,
                salience_score REAL DEFAULT 0.5,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                access_count INTEGER DEFAULT 0,
                last_accessed TEXT,
                metadata TEXT
            )
        """)

        # Task outcomes table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS task_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_description TEXT NOT NULL,
                outcome TEXT NOT NULL,
                success BOOLEAN NOT NULL,
                session_id TEXT,
                timestamp TEXT NOT NULL,
                metadata TEXT
            )
        """)

        # Session data table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT UNIQUE NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                summary TEXT,
                metadata TEXT
            )
        """)

        # Indices for faster queries
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_fact_key ON facts(fact_key)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_salience ON facts(salience_score)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_session ON task_outcomes(session_id)")

        conn.commit()
        conn.close()

    def _generate_fact_key(self, content: str) -> str:
        """Generate unique key for a fact"""
        return hashlib.md5(content.encode()).hexdigest()[:16]

    def save_fact(
        self,
        content: str,
        source: str = None,
        salience_score: float = 0.5,
        metadata: Dict = None
    ) -> bool:
        """
        Save a fact to LTM

        Args:
            content: The fact content
            source: Source of the fact
            salience_score: Importance score (0-1)
            metadata: Additional metadata

        Returns:
            True if saved, False if rejected (low salience)
        """
        if salience_score < self.min_salience_score:
            return False

        fact_key = self._generate_fact_key(content)
        now = datetime.now().isoformat()

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute("""
                INSERT INTO facts (fact_key, content, source, salience_score, created_at, updated_at, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(fact_key) DO UPDATE SET
                    content = excluded.content,
                    salience_score = excluded.salience_score,
                    updated_at = excluded.updated_at,
                    access_count = access_count + 1
            """, (
                fact_key,
                content,
                source,
                salience_score,
                now,
                now,
                json.dumps(metadata) if metadata else None
            ))
            conn.commit()
            return True
        except Exception as e:
            print(f"Error saving fact: {e}")
            return False
        finally:
            conn.close()

    def retrieve_facts(
        self,
        query: str = None,
        limit: int = 10,
        min_score: float = 0.0
    ) -> List[Dict]:
        """
        Retrieve facts from LTM

        Args:
            query: Optional search query (basic text match)
            limit: Maximum number of facts to retrieve
            min_score: Minimum salience score

        Returns:
            List of fact dictionaries
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        if query:
            cursor.execute("""
                SELECT * FROM facts
                WHERE content LIKE ? AND salience_score >= ?
                ORDER BY salience_score DESC, updated_at DESC
                LIMIT ?
            """, (f"%{query}%", min_score, limit))
        else:
            cursor.execute("""
                SELECT * FROM facts
                WHERE salience_score >= ?
                ORDER BY salience_score DESC, updated_at DESC
                LIMIT ?
            """, (min_score, limit))

        rows = cursor.fetchall()
        conn.close()

        facts = []
        for row in rows:
            facts.append({
                "id": row[0],
                "fact_key": row[1],
                "content": row[2],
                "source": row[3],
                "salience_score": row[4],
                "created_at": row[5],
                "updated_at": row[6],
                "access_count": row[7],
                "last_accessed": row[8],
                "metadata": json.loads(row[9]) if row[9] else {}
            })

        # Update access count
        self._update_access_times([f["id"] for f in facts])

        return facts

    def _update_access_times(self, fact_ids: List[int]):
        """Update access count and timestamp for facts"""
        if not fact_ids:
            return

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        now = datetime.now().isoformat()

        for fact_id in fact_ids:
            cursor.execute("""
                UPDATE facts
                SET access_count = access_count + 1,
                    last_accessed = ?
                WHERE id = ?
            """, (now, fact_id))

        conn.commit()
        conn.close()

    def save_task_outcome(
        self,
        task_description: str,
        outcome: str,
        success: bool,
        session_id: str = None,
        metadata: Dict = None
    ):
        """
        Save a task outcome

        Args:
            task_description: Description of the task
            outcome: What happened
            success: Whether task succeeded
            session_id: Optional session identifier
            metadata: Additional metadata
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO task_outcomes (task_description, outcome, success, session_id, timestamp, metadata)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            task_description,
            outcome,
            success,
            session_id,
            datetime.now().isoformat(),
            json.dumps(metadata) if metadata else None
        ))

        conn.commit()
        conn.close()

    def get_task_outcomes(
        self,
        session_id: str = None,
        success_only: bool = False,
        limit: int = 10
    ) -> List[Dict]:
        """
        Retrieve task outcomes

        Args:
            session_id: Filter by session
            success_only: Only successful outcomes
            limit: Maximum number to retrieve

        Returns:
            List of task outcome dictionaries
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        query = "SELECT * FROM task_outcomes WHERE 1=1"
        params = []

        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)

        if success_only:
            query += " AND success = 1"

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        outcomes = []
        for row in rows:
            outcomes.append({
                "id": row[0],
                "task_description": row[1],
                "outcome": row[2],
                "success": bool(row[3]),
                "session_id": row[4],
                "timestamp": row[5],
                "metadata": json.loads(row[6]) if row[6] else {}
            })

        return outcomes

    def start_session(self, session_id: str, metadata: Dict = None):
        """Start a new session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT OR REPLACE INTO sessions (session_id, start_time, metadata)
            VALUES (?, ?, ?)
        """, (session_id, datetime.now().isoformat(), json.dumps(metadata) if metadata else None))

        conn.commit()
        conn.close()

    def end_session(self, session_id: str, summary: str = None):
        """End a session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            UPDATE sessions
            SET end_time = ?, summary = ?
            WHERE session_id = ?
        """, (datetime.now().isoformat(), summary, session_id))

        conn.commit()
        conn.close()

    def get_stats(self) -> Dict:
        """Get LTM statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM facts")
        num_facts = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM task_outcomes")
        num_outcomes = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM sessions")
        num_sessions = cursor.fetchone()[0]

        cursor.execute("SELECT AVG(salience_score) FROM facts")
        avg_salience = cursor.fetchone()[0] or 0

        conn.close()

        return {
            "num_facts": num_facts,
            "num_task_outcomes": num_outcomes,
            "num_sessions": num_sessions,
            "avg_salience_score": avg_salience
        }

    def clear_all(self):
        """Clear all data (use with caution!)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("DELETE FROM facts")
        cursor.execute("DELETE FROM task_outcomes")
        cursor.execute("DELETE FROM sessions")

        conn.commit()
        conn.close()


if __name__ == "__main__":
    # Example usage
    ltm = LongTermMemory()

    # Save some facts
    ltm.save_fact("GPT-4 is a large language model by OpenAI", salience_score=0.8)
    ltm.save_fact("Transformers use attention mechanisms", salience_score=0.9)
    ltm.save_fact("RAG improves retrieval accuracy", salience_score=0.7)

    # Save task outcome
    ltm.save_task_outcome(
        task_description="Answer question about transformers",
        outcome="Successfully explained attention mechanism",
        success=True
    )

    # Retrieve facts
    facts = ltm.retrieve_facts(limit=5)
    print("Retrieved facts:")
    for fact in facts:
        print(f"  - {fact['content']} (score: {fact['salience_score']})")

    # Get stats
    print("\nLTM Statistics:")
    print(json.dumps(ltm.get_stats(), indent=2))
