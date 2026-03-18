# Recommendations as SQL Queries: Serving a pgvector-Powered Recommender with FastAPI

In the previous article, I trained a collaborative filtering model and stored the learned embeddings in PostgreSQL with pgvector. The user vectors and item vectors are sitting in database tables, indexed and ready.

Now comes the fun part: *actually using them*.

Here's what I wanted to prove: getting recommendations doesn't need to be complicated. No model server. No separate inference infrastructure. Just a FastAPI service that runs SQL queries. The database does the heavy lifting — finding similar vectors is what pgvector was built for.

And honestly? It's almost anticlimactic how simple it turns out to be. The recommendation logic is a single SQL query.

In this article, I'll walk through building the API service, packaging it with Docker, and connecting everything together. Let's get into it.

## What We're Building

```
┌─────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Client    │     │     FastAPI     │     │   PostgreSQL    │
│  (browser,  │ ──▶ │     Service     │ ──▶ │   + pgvector    │
│    app)     │     │                 │     │  (embeddings)   │
└─────────────┘     └─────────────────┘     └─────────────────┘
      │                     │
      │    GET /recommendations/user/123
      │    GET /recommendations/item/456
      │
      └─────────────────────┘
```

Two endpoints:
- **User recommendations**: "Given user X, what items should we recommend?"
- **Similar items**: "Given item Y, what other items are similar?"

Both work the same way under the hood: find the vectors closest to a query vector using inner product similarity.

## The Core Query

Before we write any Python, let me show you the SQL. This is the entire recommendation logic:

```sql
SELECT
    i.item_id,
    (u.embedding <#> i.embedding) * -1 AS score
FROM user_embeddings u
CROSS JOIN item_embeddings i
WHERE u.user_id = 'user_123'
ORDER BY u.embedding <#> i.embedding
LIMIT 10;
```

That's it. The `<#>` operator computes negative inner product (pgvector returns negative so that ORDER BY ascending gives you the highest similarities first). We multiply by -1 to get the actual score.

For similar items, it's nearly identical:

```sql
SELECT
    i2.item_id,
    (i1.embedding <#> i2.embedding) * -1 AS score
FROM item_embeddings i1
CROSS JOIN item_embeddings i2
WHERE i1.item_id = 'product_42'
  AND i2.item_id != 'product_42'
ORDER BY i1.embedding <#> i2.embedding
LIMIT 10;
```

The HNSW index makes these queries fast — we're talking milliseconds even with thousands of items. For millions, you'd tune the index parameters and maybe add a two-stage retrieval (approximate search for candidates, then exact re-ranking), but the pattern stays the same.

## Project Structure

Here's how I organized the API code:

```
part-2/
├── src/
│   ├── __init__.py
│   ├── config.py      # Settings from environment
│   ├── database.py    # Connection pool and queries
│   ├── schemas.py     # Pydantic models
│   ├── routes.py      # API endpoints
│   └── main.py        # FastAPI app
├── scripts/
│   └── init_db.sql    # Database schema
├── tests/
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Database Layer

First, the connection handling. I'm using a connection pool because creating a new connection for every request is wasteful:

```python
from psycopg2.pool import ThreadedConnectionPool
from pgvector.psycopg2 import register_vector

_pool: ThreadedConnectionPool | None = None

def init_pool(min_connections: int = 2, max_connections: int = 10) -> None:
    global _pool
    if _pool is None:
        _pool = ThreadedConnectionPool(
            min_connections,
            max_connections,
            settings.database_url,
        )

@contextmanager
def get_connection() -> Generator:
    conn = _pool.getconn()
    register_vector(conn)  # Enable pgvector types
    try:
        yield conn
    finally:
        _pool.putconn(conn)
```

Then the actual recommendation function:

```python
def get_user_recommendations(
    user_id: str,
    limit: int = 10,
) -> List[Tuple[str, float]]:
    """Get item recommendations for a user using vector similarity."""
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
```

Similar items follows the same pattern. The database does all the work.

## FastAPI Routes

The API layer is thin — it just validates input, calls the database functions, and formats the response:

```python
from fastapi import APIRouter, HTTPException, Query

router = APIRouter()

@router.get(
    "/recommendations/user/{user_id}",
    response_model=UserRecommendationsResponse,
)
async def get_recommendations_for_user(
    user_id: str,
    limit: int = Query(default=10, ge=1, le=100),
):
    """Get personalized item recommendations for a user."""
    recommendations = get_user_recommendations(user_id, limit)

    if not recommendations:
        raise HTTPException(
            status_code=404,
            detail=f"User '{user_id}' not found",
        )

    return UserRecommendationsResponse(
        user_id=user_id,
        recommendations=[
            RecommendationItem(item_id=item_id, score=score)
            for item_id, score in recommendations
        ],
        count=len(recommendations),
    )


@router.get(
    "/recommendations/item/{item_id}",
    response_model=SimilarItemsResponse,
)
async def get_similar_items_for_item(
    item_id: str,
    limit: int = Query(default=10, ge=1, le=100),
):
    """Get items similar to a specific item."""
    similar_items = get_similar_items(item_id, limit)

    if not similar_items:
        raise HTTPException(
            status_code=404,
            detail=f"Item '{item_id}' not found",
        )

    return SimilarItemsResponse(
        item_id=item_id,
        similar_items=[
            RecommendationItem(item_id=sim_id, score=score)
            for sim_id, score in similar_items
        ],
        count=len(similar_items),
    )
```

## The FastAPI App

The main app wires everything together with proper lifecycle management:

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialize connection pool
    init_pool()
    yield
    # Shutdown: close connections
    close_pool()

app = FastAPI(
    title="VectorDB Recommender API",
    description="Recommendations powered by pgvector",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
```

## Docker Setup

The Dockerfile is straightforward:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir -e .

COPY src/ ./src/

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

And docker-compose brings up both the database and API:

```yaml
version: '3.8'

services:
  postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: recommender
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data
      - ./scripts/init_db.sql:/docker-entrypoint-initdb.d/init_db.sql
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 5s
      timeout: 5s
      retries: 5

  api:
    build: .
    environment:
      DATABASE_URL: postgresql://postgres:postgres@postgres:5432/recommender
    ports:
      - "8000:8000"
    depends_on:
      postgres:
        condition: service_healthy

volumes:
  postgres_data:
```

Notice the healthcheck on postgres — the API waits for the database to be ready before starting. No more race conditions on startup.

## Testing the API

Start everything with:

```sh
docker-compose up -d
```

Then test the endpoints:

```sh
# Health check
curl http://localhost:8000/health

# User recommendations
curl http://localhost:8000/recommendations/user/user_123?limit=5

# Similar items
curl http://localhost:8000/recommendations/item/product_42?limit=5

# Stats
curl http://localhost:8000/stats
```

Sample response for user recommendations:

```json
{
  "user_id": "user_123",
  "recommendations": [
    {"item_id": "product_89", "score": 0.8934},
    {"item_id": "product_156", "score": 0.8721},
    {"item_id": "product_42", "score": 0.8654},
    {"item_id": "product_203", "score": 0.8512},
    {"item_id": "product_77", "score": 0.8401}
  ],
  "count": 5
}
```

## The Power of SQL

Here's where this approach really shines. Say you want to add business logic:

**Only recommend in-stock items:**
```sql
SELECT i.item_id, (u.embedding <#> i.embedding) * -1 AS score
FROM user_embeddings u
CROSS JOIN item_embeddings i
JOIN inventory inv ON i.item_id = inv.item_id
WHERE u.user_id = %s AND inv.quantity > 0
ORDER BY u.embedding <#> i.embedding
LIMIT %s;
```

**Exclude items the user already purchased:**
```sql
SELECT i.item_id, (u.embedding <#> i.embedding) * -1 AS score
FROM user_embeddings u
CROSS JOIN item_embeddings i
LEFT JOIN purchases p ON i.item_id = p.item_id AND p.user_id = u.user_id
WHERE u.user_id = %s AND p.item_id IS NULL
ORDER BY u.embedding <#> i.embedding
LIMIT %s;
```

**Recommend only from a specific category:**
```sql
SELECT i.item_id, (u.embedding <#> i.embedding) * -1 AS score
FROM user_embeddings u
CROSS JOIN item_embeddings i
JOIN products p ON i.item_id = p.item_id
WHERE u.user_id = %s AND p.category = 'electronics'
ORDER BY u.embedding <#> i.embedding
LIMIT %s;
```

Try doing that with `model.recommend()`. You'd be filtering results after retrieval, wasting computation on items you're going to throw away anyway.

## What's Next

We now have a running recommendation API. The full stack:
- PostgreSQL with pgvector stores the embeddings
- HNSW indexes make similarity search fast
- FastAPI serves the recommendations
- Docker packages everything together

In the next article, I'll build a simple frontend to visualize the recommendations — a React app where you can enter a user ID, see their recommendations, click on items to find similar products, and watch the scores update in real-time.

## Try It Yourself

The code is on GitHub. To run locally:

```sh
cd part-2
docker-compose up -d

# Check the logs
docker-compose logs -f api

# Test the endpoints
curl http://localhost:8000/health
curl http://localhost:8000/recommendations/user/user_0?limit=5
```

Make sure you've run the training pipeline from Part 1 first to populate the embeddings!

If you're using this for something interesting, I'd love to hear about it.
