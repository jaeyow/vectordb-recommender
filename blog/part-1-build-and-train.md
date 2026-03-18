# What If We Stored Embeddings Like Regular Data?: Building a Modern Recommender with pgvector

A couple of years ago, I wrote about building a recommender system using matrix factorization. I trained an ALS model with the [Implicit](https://github.com/benfred/implicit) library, orchestrated it with [Metaflow](https://metaflow.org/), and tracked experiments with [Comet ML](https://www.comet.com/). It worked well.

But here's the thing — every time I wanted to get recommendations, I had to load the entire model into memory. The model held all the user and item "factors" (fancy word for learned vectors), and calling `model.recommend()` would compute similarity on the fly. For a few thousand items, that's fine. For millions? That's when you start sweating about memory and latency.

I kept thinking: *what if I could just store those vectors in a database and query them like regular data?*

Turns out, that's exactly what [pgvector](https://github.com/pgvector/pgvector) lets you do. It's a PostgreSQL extension that adds vector similarity search — think of it as giving Postgres the ability to find "similar" rows based on embeddings rather than exact matches. And the best part? I already know SQL.

So I rebuilt my recommender. Same training approach (collaborative filtering with ALS), but instead of keeping the model around, I extract the learned embeddings and store them in pgvector. Recommendations become SQL queries. Similar items become SQL queries. Everything becomes SQL queries.

In this article, I'll walk you through building the training pipeline: loading the data, training the model, and storing embeddings in pgvector. Let's get into it.

## What We're Building

Here's the high-level flow:

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Interaction   │     │   Train ALS     │     │    Store in     │
│      Data       │ ──▶ │     Model       │ ──▶ │    pgvector     │
│  (views, buys)  │     │   (Implicit)    │     │  (embeddings)   │
└─────────────────┘     └─────────────────┘     └─────────────────┘
         │                      │                       │
         │                      ▼                       │
         │              ┌─────────────────┐             │
         │              │    Comet ML     │             │
         │              │  (experiment    │             │
         │              │   tracking)     │             │
         │              └─────────────────┘             │
         │                                              │
         └──────────────── Metaflow ────────────────────┘
```

**Metaflow** orchestrates the whole pipeline — it's my go-to for ML workflows because it handles data passing between steps and makes scaling to the cloud straightforward.

**Implicit** does the actual machine learning. ALS (Alternating Least Squares) learns two sets of vectors: one for users, one for items. The dot product between a user vector and an item vector predicts how much that user would like that item.

**Comet ML** tracks everything — hyperparameters, metrics, artifacts. When you're tuning models, you need to know what you tried and what worked.

**pgvector** is where the magic happens. Instead of calling `model.recommend()`, we'll query the database: "find me the items whose vectors are closest to this user's vector."

## The Old Way vs. The New Way

Before diving into code, let me show you what changes:

| Aspect | Old Approach | New Approach (pgvector) |
|--------|--------------|-------------------------|
| Generate embeddings | Implicit (ALS) | Implicit (ALS) |
| Store embeddings | In the model file | PostgreSQL with pgvector |
| Get recommendations | `model.recommend()` | SQL with vector similarity |
| Similar items | `model.similar_items()` | SQL with vector similarity |
| Filtering | Manual post-processing | Native SQL WHERE clauses |
| Scaling | Load full model in memory | Database handles it |

The training stays the same. What changes is where we put the results and how we query them.

Here's what I love about this approach: want recommendations only for in-stock items? Add a WHERE clause. Want to exclude items the user already bought? JOIN with a purchases table. The database does what databases do best.

## The Dataset

I'm using the same synthetic data that mimics the [AWS Retail Demo Store](https://github.com/aws-samples/retail-demo-store) — about 10,000 users, 500 products, and 100,000 interactions. The interactions have different types: views, add-to-cart, purchases, wishlists. Each type gets a different confidence weight because a purchase means more than a page view.

```python
confidence_weights = {
    "view": 1.0,
    "add_to_cart": 2.0,
    "purchase": 4.0,
    "wishlist": 1.5,
}
```

This is implicit feedback — we don't have star ratings, just behavioral signals. The ALS algorithm handles this by treating interactions as "confidence" in the user's preference, not the preference itself.

## Building the Interaction Matrix

The first real step is turning raw event data into a sparse matrix. Rows are users, columns are items, and values are aggregated confidence scores.

```python
def build_interaction_matrix(
    interactions: pd.DataFrame,
    user_to_idx: dict,
    item_to_idx: dict,
    confidence_weights: dict,
) -> csr_matrix:
    """Build a sparse user-item interaction matrix with confidence weights."""
    n_users = len(user_to_idx)
    n_items = len(item_to_idx)

    # Map IDs to matrix indices
    interactions = interactions.copy()
    interactions["user_idx"] = interactions["user_id"].map(user_to_idx)
    interactions["item_idx"] = interactions["item_id"].map(item_to_idx)

    # Apply confidence weights based on event type
    interactions["confidence"] = interactions["event_type"].map(
        lambda x: confidence_weights.get(x, 1.0)
    )

    # Aggregate confidence scores for each user-item pair
    aggregated = (
        interactions.groupby(["user_idx", "item_idx"])["confidence"]
        .sum()
        .reset_index()
    )

    # Build sparse matrix
    matrix = csr_matrix(
        (
            aggregated["confidence"].values,
            (aggregated["user_idx"].values, aggregated["item_idx"].values),
        ),
        shape=(n_users, n_items),
    )

    return matrix
```

Why sparse? Because most users interact with a tiny fraction of available items. A dense matrix for 100,000 users and 10,000 items would have a billion entries. The sparse matrix only stores the non-zero ones — in our case, about 100,000 interactions. That's a 99.99% reduction in storage.

## Training the Model

Training is straightforward with Implicit:

```python
from implicit.als import AlternatingLeastSquares

def train_als_model(
    train_matrix: csr_matrix,
    factors: int = 64,
    regularization: float = 0.01,
    iterations: int = 20,
) -> AlternatingLeastSquares:
    """Train an ALS model for collaborative filtering."""
    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        use_gpu=False,
    )

    # Train the model (implicit expects item-user matrix)
    model.fit(train_matrix.T)

    return model
```

After training, `model.user_factors` is a numpy array of shape `(n_users, 64)` and `model.item_factors` is `(n_items, 64)`. These are our embeddings — 64-dimensional vectors that encode user preferences and item characteristics.

The dot product between a user vector and an item vector gives us the predicted "score" for that user-item pair. Higher score = stronger recommendation.

## Storing Embeddings in pgvector

Here's where things get interesting. We need to:
1. Create tables for user and item embeddings
2. Create HNSW indexes for fast similarity search
3. Insert the normalized embeddings

First, the schema:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE user_embeddings (
    user_id TEXT PRIMARY KEY,
    user_idx INTEGER NOT NULL,
    embedding VECTOR(64) NOT NULL,
    updated_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE item_embeddings (
    item_id TEXT PRIMARY KEY,
    item_idx INTEGER NOT NULL,
    embedding VECTOR(64) NOT NULL,
    updated_at TIMESTAMP DEFAULT NOW()
);
```

The `VECTOR(64)` type is pgvector's way of storing fixed-dimension vectors. Then we add HNSW indexes:

```sql
CREATE INDEX idx_user_embeddings_hnsw
ON user_embeddings
USING hnsw (embedding vector_ip_ops)
WITH (m = 16, ef_construction = 64);

CREATE INDEX idx_item_embeddings_hnsw
ON item_embeddings
USING hnsw (embedding vector_ip_ops)
WITH (m = 16, ef_construction = 64);
```

A quick note on `vector_ip_ops`: that tells pgvector to use inner product for similarity. For normalized vectors (which we'll have), inner product equals cosine similarity. The HNSW index is an approximate nearest neighbor algorithm — it trades a tiny bit of accuracy for massive speed improvements.

Now the Python code to store embeddings:

```python
from pgvector.psycopg2 import register_vector
from psycopg2.extras import execute_batch

def store_item_embeddings(
    conn,
    embeddings: np.ndarray,
    idx_to_item: dict,
    batch_size: int = 1000,
) -> None:
    """Store item embeddings in the database."""
    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE item_embeddings")

        data = [
            (str(idx_to_item[idx]), idx, embedding.tolist())
            for idx, embedding in enumerate(embeddings)
            if idx in idx_to_item
        ]

        execute_batch(
            cur,
            """
            INSERT INTO item_embeddings (item_id, item_idx, embedding)
            VALUES (%s, %s, %s)
            ON CONFLICT (item_id) DO UPDATE
            SET embedding = EXCLUDED.embedding,
                updated_at = NOW()
            """,
            data,
            page_size=batch_size,
        )

        conn.commit()

    print(f"Stored {len(data)} item embeddings")
```

One crucial step before storing: normalize the embeddings. When vectors have unit length, inner product gives us cosine similarity directly:

```python
def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Normalize embeddings to unit length."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
    return embeddings / norms
```

## The Metaflow Pipeline

Everything comes together in a Metaflow flow:

```python
from metaflow import FlowSpec, Parameter, step

class RecommenderTrainingFlow(FlowSpec):
    factors = Parameter("factors", default=64)
    regularization = Parameter("regularization", default=0.01)
    iterations = Parameter("iterations", default=20)

    @step
    def start(self):
        self.config = get_config()
        self.next(self.load_data)

    @step
    def load_data(self):
        self.interactions = load_interactions("data")
        print(f"Loaded {len(self.interactions)} interactions")
        self.next(self.prepare_matrix)

    @step
    def prepare_matrix(self):
        # Create mappings and build sparse matrix
        self.user_to_idx, self.idx_to_user, \
        self.item_to_idx, self.idx_to_item = create_user_item_mappings(
            self.interactions
        )
        self.train_matrix, self.test_matrix = train_test_split(
            build_interaction_matrix(...)
        )
        self.next(self.train_model)

    @step
    def train_model(self):
        self.model = train_als_model(self.train_matrix, ...)
        self.next(self.evaluate)

    @step
    def evaluate(self):
        self.metrics = evaluate_model(self.model, ...)
        self.next(self.store_embeddings)

    @step
    def store_embeddings(self):
        user_emb = normalize_embeddings(self.model.user_factors)
        item_emb = normalize_embeddings(self.model.item_factors)

        conn = get_connection(self.config.database.url)
        init_database(conn, embedding_dim=self.factors)
        store_user_embeddings(conn, user_emb, self.idx_to_user)
        store_item_embeddings(conn, item_emb, self.idx_to_item)
        conn.close()
        self.next(self.end)

    @step
    def end(self):
        print(f"Training complete! Metrics: {self.metrics}")
```

Run it with:

```sh
python src/flow.py run --factors 64 --iterations 20
```

## What's Next

At this point, we have:
- A trained ALS model
- User and item embeddings stored in PostgreSQL with pgvector
- HNSW indexes ready for fast similarity search

The beauty of this approach is that our "model" is now just database rows. We can query it with SQL, update individual embeddings without retraining everything, and scale horizontally like any other database workload.

In the next article, I'll build the FastAPI service that queries these embeddings and serves recommendations. We'll see how a simple SQL query replaces `model.recommend()` — and how we can add filtering and business logic that would have been painful with the old approach.

## Try It Yourself

The code is available on GitHub. To run the training pipeline:

```sh
cd part-1
python -m venv venv && source venv/bin/activate
pip install -e .
python scripts/download_data.py
python src/flow.py run
```

You'll need a PostgreSQL instance with pgvector installed. The easiest way:

```sh
docker run -d --name pgvector \
  -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

If you build something with this, I'd love to hear about it.
