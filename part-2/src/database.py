"""Database connection and operations for the API."""

from contextlib import contextmanager
from typing import Generator, List, Tuple

import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.pool import ThreadedConnectionPool

from .config import settings

# Connection pool
_pool: ThreadedConnectionPool | None = None


def init_pool(min_connections: int = 2, max_connections: int = 10) -> None:
    """Initialize the database connection pool."""
    global _pool
    if _pool is None:
        _pool = ThreadedConnectionPool(
            min_connections,
            max_connections,
            settings.database_url,
        )


def close_pool() -> None:
    """Close the database connection pool."""
    global _pool
    if _pool is not None:
        _pool.closeall()
        _pool = None


@contextmanager
def get_connection() -> Generator:
    """
    Get a database connection from the pool.

    Usage:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
    """
    if _pool is None:
        init_pool()

    conn = _pool.getconn()
    register_vector(conn)

    try:
        yield conn
    finally:
        _pool.putconn(conn)


def get_user_recommendations(
    user_id: str,
    limit: int = 10,
) -> List[Tuple[str, float]]:
    """
    Get item recommendations for a user using vector similarity.

    Args:
        user_id: User ID
        limit: Number of recommendations

    Returns:
        List of (item_id, score) tuples
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            # Check if user exists
            cur.execute(
                "SELECT 1 FROM user_embeddings WHERE user_id = %s",
                (user_id,),
            )
            if cur.fetchone() is None:
                return []

            # Get recommendations using inner product similarity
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
    item_id: str,
    limit: int = 10,
) -> List[Tuple[str, float]]:
    """
    Get similar items using vector similarity.

    Args:
        item_id: Item ID
        limit: Number of similar items

    Returns:
        List of (item_id, score) tuples
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            # Check if item exists
            cur.execute(
                "SELECT 1 FROM item_embeddings WHERE item_id = %s",
                (item_id,),
            )
            if cur.fetchone() is None:
                return []

            # Get similar items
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


def get_embedding_stats() -> dict:
    """
    Get statistics about stored embeddings.

    Returns:
        Dictionary with embedding counts
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM user_embeddings")
            n_users = cur.fetchone()[0]

            cur.execute("SELECT COUNT(*) FROM item_embeddings")
            n_items = cur.fetchone()[0]

            return {
                "n_users": n_users,
                "n_items": n_items,
            }


def check_database_health() -> bool:
    """
    Check if database is healthy and has data.

    Returns:
        True if database is healthy
    """
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return True
    except Exception:
        return False
