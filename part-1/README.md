# Part 1: Training Pipeline

This part covers building the training pipeline for the recommender system.

## Overview

1. Load user-item interaction data from AWS Retail Demo Store
2. Build sparse interaction matrix with confidence weights
3. Train ALS model using Implicit library
4. Log experiments to Comet ML
5. Store user and item embeddings in PostgreSQL with pgvector

## Setup

```bash
# Create virtual environment and install dependencies
uv sync

# Set up environment variables
cp .env.example .env
# Edit .env with your configuration
```

## Environment Variables

Create a `.env` file with:

```
# Database
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/recommender

# Comet ML
COMET_API_KEY=your_api_key
COMET_PROJECT_NAME=vectordb-recommender
COMET_WORKSPACE=your_workspace

# Model parameters
ALS_FACTORS=64
ALS_REGULARIZATION=0.01
ALS_ITERATIONS=200
ALS_ALPHA=40
ALS_EVAL_METRIC=hit_rate
```

## Running the Pipeline

```bash
# Download the data first
uv run python scripts/download_data.py

# Run the Metaflow pipeline
uv run python src/flow.py run
```

## Pipeline Steps

1. **start** - Initialize configuration
2. **load_data** - Load interaction data
3. **prepare_matrix** - Build sparse user-item matrix
4. **train_model** - Train ALS with hyperparameters
5. **evaluate** - Calculate Hit Rate@K or MAP@K metrics (configurable via `ALS_EVAL_METRIC`)
6. **store_embeddings** - Save vectors to pgvector
7. **end** - Register model in Comet
