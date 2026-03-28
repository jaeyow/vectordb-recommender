"""Store and retrieve embeddings from PostgreSQL with pgvector."""

from typing import List, Tuple

import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.extras import execute_batch


def get_connection(database_url: str):
    """
    Create a database connection with pgvector support.

    Args:
        database_url: PostgreSQL connection URL

    Returns:
        Database connection
    """
    conn = psycopg2.connect(database_url)
    register_vector(conn)
    return conn


def init_database(conn, embedding_dim: int = 64) -> None:
    """
    Initialize the database schema for storing embeddings.

    Creates the pgvector extension and embedding tables if they don't exist.

    Args:
        conn: Database connection
        embedding_dim: Dimension of the embedding vectors
    """
    with conn.cursor() as cur:
        # Enable pgvector extension
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")

        # Drop and recreate tables to ensure the embedding dimension is always correct
        cur.execute("DROP TABLE IF EXISTS user_embeddings")
        cur.execute("DROP TABLE IF EXISTS item_embeddings")

        cur.execute(f"""
            CREATE TABLE user_embeddings (
                user_id TEXT PRIMARY KEY,
                user_idx INTEGER NOT NULL,
                embedding VECTOR({embedding_dim}) NOT NULL,
                updated_at TIMESTAMP DEFAULT NOW()
            )
        """)

        cur.execute(f"""
            CREATE TABLE item_embeddings (
                item_id TEXT PRIMARY KEY,
                item_idx INTEGER NOT NULL,
                embedding VECTOR({embedding_dim}) NOT NULL,
                updated_at TIMESTAMP DEFAULT NOW()
            )
        """)

        # Create HNSW indexes for fast similarity search
        # Using inner product (vector_ip_ops) for recommendation scoring
        cur.execute("""
            CREATE INDEX idx_user_embeddings_hnsw
            ON user_embeddings
            USING hnsw (embedding vector_ip_ops)
            WITH (m = 16, ef_construction = 64)
        """)

        cur.execute("""
            CREATE INDEX idx_item_embeddings_hnsw
            ON item_embeddings
            USING hnsw (embedding vector_ip_ops)
            WITH (m = 16, ef_construction = 64)
        """)

        conn.commit()


def store_user_embeddings(
    conn,
    embeddings: np.ndarray,
    idx_to_user: dict,
    batch_size: int = 1000,
) -> None:
    """
    Store user embeddings in the database.

    Args:
        conn: Database connection
        embeddings: User embeddings array of shape (n_users, embedding_dim)
        idx_to_user: Mapping from matrix index to user ID
        batch_size: Number of records to insert per batch
    """
    with conn.cursor() as cur:
        # Clear existing embeddings
        cur.execute("TRUNCATE TABLE user_embeddings")

        # Prepare data for batch insert
        data = [
            (str(idx_to_user[idx]), idx, embedding.tolist())
            for idx, embedding in enumerate(embeddings)
            if idx in idx_to_user
        ]

        # Batch insert
        execute_batch(
            cur,
            """
            INSERT INTO user_embeddings (user_id, user_idx, embedding)
            VALUES (%s, %s, %s)
            ON CONFLICT (user_id) DO UPDATE
            SET user_idx = EXCLUDED.user_idx,
                embedding = EXCLUDED.embedding,
                updated_at = NOW()
            """,
            data,
            page_size=batch_size,
        )

        conn.commit()

    print(f"Stored {len(data)} user embeddings")


def store_item_embeddings(
    conn,
    embeddings: np.ndarray,
    idx_to_item: dict,
    batch_size: int = 1000,
) -> None:
    """
    Store item embeddings in the database.

    Args:
        conn: Database connection
        embeddings: Item embeddings array of shape (n_items, embedding_dim)
        idx_to_item: Mapping from matrix index to item ID
        batch_size: Number of records to insert per batch
    """
    with conn.cursor() as cur:
        # Clear existing embeddings
        cur.execute("TRUNCATE TABLE item_embeddings")

        # Prepare data for batch insert
        data = [
            (str(idx_to_item[idx]), idx, embedding.tolist())
            for idx, embedding in enumerate(embeddings)
            if idx in idx_to_item
        ]

        # Batch insert
        execute_batch(
            cur,
            """
            INSERT INTO item_embeddings (item_id, item_idx, embedding)
            VALUES (%s, %s, %s)
            ON CONFLICT (item_id) DO UPDATE
            SET item_idx = EXCLUDED.item_idx,
                embedding = EXCLUDED.embedding,
                updated_at = NOW()
            """,
            data,
            page_size=batch_size,
        )

        conn.commit()

    print(f"Stored {len(data)} item embeddings")


def get_user_embedding(conn, user_id: str) -> Tuple[int, np.ndarray]:
    """
    Retrieve a user's embedding from the database.

    Args:
        conn: Database connection
        user_id: User ID

    Returns:
        Tuple of (user_idx, embedding)
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT user_idx, embedding FROM user_embeddings WHERE user_id = %s",
            (user_id,),
        )
        result = cur.fetchone()

        if result is None:
            raise ValueError(f"User {user_id} not found")

        return result[0], np.array(result[1])


def get_item_embedding(conn, item_id: str) -> Tuple[int, np.ndarray]:
    """
    Retrieve an item's embedding from the database.

    Args:
        conn: Database connection
        item_id: Item ID

    Returns:
        Tuple of (item_idx, embedding)
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT item_idx, embedding FROM item_embeddings WHERE item_id = %s",
            (item_id,),
        )
        result = cur.fetchone()

        if result is None:
            raise ValueError(f"Item {item_id} not found")

        return result[0], np.array(result[1])


def get_recommendations_for_user(
    conn,
    user_id: str,
    limit: int = 10,
) -> List[Tuple[str, float]]:
    """
    Get item recommendations for a user using vector similarity.

    Uses inner product for scoring (vectors should be normalized).

    Args:
        conn: Database connection
        user_id: User ID
        limit: Number of recommendations

    Returns:
        List of (item_id, score) tuples
    """
    with conn.cursor() as cur:
        # Use inner product similarity (<#>) for recommendation scoring
        # The <#> operator returns negative inner product, so we multiply by -1
        cur.execute(
            """
            SELECT
                i.item_id,
                (u.embedding <#> i.embedding) * -1 AS score
            FROM user_embeddings u
            CROSS JOIN item_embeddings i
            WHERE u.user_id = %s
            ORDER BY u.embedding <#> i.embedding
            LIMIT %s
            """,
            (user_id, limit),
        )
        return cur.fetchall()


def get_similar_items(
    conn,
    item_id: str,
    limit: int = 10,
) -> List[Tuple[str, float]]:
    """
    Get similar items using vector similarity.

    Args:
        conn: Database connection
        item_id: Item ID
        limit: Number of similar items

    Returns:
        List of (item_id, score) tuples
    """
    with conn.cursor() as cur:
        # Find items with similar embeddings
        cur.execute(
            """
            SELECT
                i2.item_id,
                (i1.embedding <#> i2.embedding) * -1 AS score
            FROM item_embeddings i1
            CROSS JOIN item_embeddings i2
            WHERE i1.item_id = %s
              AND i2.item_id != %s
            ORDER BY i1.embedding <#> i2.embedding
            LIMIT %s
            """,
            (item_id, item_id, limit),
        )
        return cur.fetchall()


def get_embedding_stats(conn) -> dict:
    """
    Get statistics about stored embeddings.

    Args:
        conn: Database connection

    Returns:
        Dictionary with embedding statistics
    """
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM user_embeddings")
        n_users = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM item_embeddings")
        n_items = cur.fetchone()[0]

        return {
            "n_users": n_users,
            "n_items": n_items,
        }
