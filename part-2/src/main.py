"""FastAPI application for the vectordb recommender service."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .database import close_pool, init_pool
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown."""
    # Startup
    init_pool()
    yield
    # Shutdown
    close_pool()


app = FastAPI(
    title="VectorDB Recommender API",
    description="""
    A recommendation service powered by collaborative filtering and pgvector.

    ## Features

    - **Personalized Recommendations**: Get item recommendations for a specific user
    - **Similar Items**: Find items similar to a given item
    - **Vector Similarity Search**: Uses pgvector with HNSW indexes for fast similarity search

    ## How It Works

    1. User and item embeddings are generated using ALS (Alternating Least Squares)
    2. Embeddings are stored in PostgreSQL with pgvector extension
    3. Recommendations are computed using inner product similarity
    """,
    version="0.1.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
