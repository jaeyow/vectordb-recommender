# Part 2: FastAPI Service and Docker

This part covers building the API service and Docker deployment.

## Overview

1. FastAPI service with recommendation endpoints
2. PostgreSQL with pgvector for vector storage
3. Docker Compose for easy deployment

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /health` | Health check |
| `GET /recommendations/user/{user_id}` | Personalized recommendations |
| `GET /recommendations/item/{item_id}` | Similar items |
| `GET /stats` | Embedding statistics |

## Quick Start with Docker

```bash
# Start all services
docker-compose up -d

# Check logs
docker-compose logs -f api

# Stop services
docker-compose down
```

## Local Development

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -e ".[dev]"

# Set up environment variables
cp .env.example .env

# Start PostgreSQL (if not using Docker)
# Make sure pgvector extension is installed

# Run the API
uvicorn src.main:app --reload --port 8000
```

## Environment Variables

```
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/recommender
API_HOST=0.0.0.0
API_PORT=8000
```

## Testing

```bash
# Run tests
pytest

# Test endpoints manually
curl http://localhost:8000/health
curl http://localhost:8000/recommendations/user/user_123?limit=5
curl http://localhost:8000/recommendations/item/product_42?limit=5
```
