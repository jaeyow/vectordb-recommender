# VectorDB Recommender

A modern recommender system built with collaborative filtering and pgvector for vector similarity search.

This project demonstrates how to build, train, and deploy a recommendation system using:
- **Implicit** library for collaborative filtering (ALS)
- **pgvector** for storing and querying embeddings
- **Metaflow** for ML pipeline orchestration
- **Comet ML** for experiment tracking
- **FastAPI** for serving recommendations
- **Docker** for deployment

## Project Structure

```
vectordb-recommender/
├── docker-compose.yml   # Full-stack deployment (all three parts)
├── part-1/              # Training pipeline (Metaflow + Implicit + pgvector)
├── part-2/              # API and deployment (FastAPI + Docker)
├── part-3/              # Frontend UI (React)
└── blog/                # Blog posts for the series
```

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and Docker Compose
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (for running the training pipeline locally)
- A [Comet ML](https://www.comet.com/) account and API key (for experiment tracking)

## Quick Start (Full Stack)

The root `docker-compose.yml` brings up all three parts together: the database, API, and frontend.

```bash
# Start all services
docker-compose up -d

# Check that everything is running
docker-compose ps

# View logs
docker-compose logs -f
```

Once running:
- **Frontend**: http://localhost:3000
- **API**: http://localhost:8000
- **API docs**: http://localhost:8000/docs

```bash
# Stop all services
docker-compose down

# Stop and remove volumes (wipes the database)
docker-compose down -v
```

## Step-by-Step Setup

### 1. Start the Database

The training pipeline needs a running PostgreSQL instance with the pgvector extension. Start just the database service:

```bash
docker-compose up -d postgres
```

### 2. Run the Training Pipeline

The pipeline downloads the AWS Retail Demo Store dataset, trains an ALS model, and stores the resulting embeddings in PostgreSQL.

```bash
cd part-1

# Copy and fill in your environment variables
cp .env.example .env
# Edit .env — set your COMET_API_KEY and COMET_WORKSPACE

# Create a virtual environment and install dependencies
uv sync
# This creates a .venv/ directory and installs all dependencies into it.
# Activate it with: source .venv/bin/activate

# Download the dataset
uv run python scripts/download_data.py

# Run the training pipeline
uv run python src/flow.py run
```

After this step, the `postgres` database will contain user and item embeddings ready to serve.

### 3. Start the API and Frontend

With embeddings loaded, bring up the remaining services:

```bash
# From the project root
docker-compose up -d api frontend
```

Or skip the frontend and just run the API locally:

```bash
cd part-2
cp .env.example .env

# Create a virtual environment and install dependencies (including dev extras)
uv sync --extra dev
# Activate it with: source .venv/bin/activate

uv run uvicorn src.main:app --reload --port 8000
```

## Environment Variables

### Part 1 — Training Pipeline (`part-1/.env`)

| Variable | Description | Default |
|---|---|---|
| `DATABASE_URL` | PostgreSQL connection string | `postgresql://postgres:postgres@localhost:5432/recommender` |
| `COMET_API_KEY` | Comet ML API key | — |
| `COMET_PROJECT_NAME` | Comet ML project name | `vectordb-recommender` |
| `COMET_WORKSPACE` | Comet ML workspace | — |
| `ALS_FACTORS` | Number of latent factors | `64` |
| `ALS_REGULARIZATION` | ALS regularization strength | `0.01` |
| `ALS_ITERATIONS` | Number of training iterations | `200` |
| `ALS_ALPHA` | Confidence scaling factor (Hu et al.) | `40` |
| `ALS_EVAL_METRIC` | Evaluation metric (`hit_rate` or `map`) | `hit_rate` |

### Part 2 — API (`part-2/.env`)

| Variable | Description | Default |
|---|---|---|
| `DATABASE_URL` | PostgreSQL connection string | `postgresql://postgres:postgres@localhost:5432/recommender` |
| `API_HOST` | Host to bind the API server | `0.0.0.0` |
| `API_PORT` | Port to bind the API server | `8000` |
| `CORS_ORIGINS` | Comma-separated allowed origins | `http://localhost:3000,http://localhost:8080` |

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Health check |
| `GET /recommendations/user/{user_id}` | Personalized recommendations for a user |
| `GET /recommendations/item/{item_id}` | Similar items |
| `GET /stats` | Embedding statistics |

## The Approach

### Old Way vs Modern Way

| Aspect | Old Approach | Modern Approach (pgvector) |
|--------|--------------|---------------------------|
| Generate embeddings | Implicit (ALS) | Implicit (ALS) |
| Store embeddings | In the model file | PostgreSQL with pgvector |
| Get recommendations | `model.recommend()` | SQL with vector similarity |
| Similar items | `model.similar_items()` | SQL with vector similarity |
| Filtering | Manual post-processing | Native SQL WHERE clauses |
| Scaling | Load full model in memory | Database handles it |

## Dataset

This project uses synthetic data modelled on the [AWS Retail Demo Store](https://github.com/aws-samples/retail-demo-store) dataset:
- ~2,500 products across 10 categories
- ~100,000 users
- ~2,000,000 user-item interactions (~20 per user)

## Blog Series

This project accompanies a three-part blog series:
1. **Part 1: Build & Train** - Creating the ML pipeline and storing embeddings
2. **Part 2: Serve & Deploy** - Building the API and Docker deployment
3. **Part 3: Frontend UI** - Visual demo of the recommender

## License

MIT
