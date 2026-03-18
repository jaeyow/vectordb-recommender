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
├── part-1/          # Training pipeline (Metaflow + Implicit + pgvector)
├── part-2/          # API and deployment (FastAPI + Docker)
├── part-3/          # Frontend UI
└── blog/            # Blog posts for the series
```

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

This project uses the [AWS Retail Demo Store](https://github.com/aws-samples/retail-demo-store) dataset:
- ~2,500 products
- ~100,000 users
- ~800,000 user-item interactions

## Blog Series

This project accompanies a three-part blog series:
1. **Part 1: Build & Train** - Creating the ML pipeline and storing embeddings
2. **Part 2: Serve & Deploy** - Building the API and Docker deployment
3. **Part 3: Frontend UI** - Visual demo of the recommender

## License

MIT
