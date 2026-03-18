-- Initialize database schema for the recommender system

-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create user embeddings table
CREATE TABLE IF NOT EXISTS user_embeddings (
    user_id TEXT PRIMARY KEY,
    user_idx INTEGER NOT NULL,
    embedding VECTOR(64) NOT NULL,
    updated_at TIMESTAMP DEFAULT NOW()
);

-- Create item embeddings table
CREATE TABLE IF NOT EXISTS item_embeddings (
    item_id TEXT PRIMARY KEY,
    item_idx INTEGER NOT NULL,
    embedding VECTOR(64) NOT NULL,
    updated_at TIMESTAMP DEFAULT NOW()
);

-- Create HNSW indexes for fast similarity search
-- Using inner product operator class (vector_ip_ops)
CREATE INDEX IF NOT EXISTS idx_user_embeddings_hnsw
ON user_embeddings
USING hnsw (embedding vector_ip_ops)
WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_item_embeddings_hnsw
ON item_embeddings
USING hnsw (embedding vector_ip_ops)
WITH (m = 16, ef_construction = 64);

-- Create index on user_idx and item_idx for faster lookups
CREATE INDEX IF NOT EXISTS idx_user_embeddings_idx ON user_embeddings (user_idx);
CREATE INDEX IF NOT EXISTS idx_item_embeddings_idx ON item_embeddings (item_idx);
