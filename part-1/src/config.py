"""Configuration settings for the training pipeline."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class DatabaseConfig:
    """Database configuration."""
    url: str = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/recommender")


@dataclass
class CometConfig:
    """Comet ML configuration."""
    api_key: str = os.getenv("COMET_API_KEY", "")
    project_name: str = os.getenv("COMET_PROJECT_NAME", "vectordb-recommender")
    workspace: str = os.getenv("COMET_WORKSPACE", "")


@dataclass
class ModelConfig:
    """Model hyperparameters."""
    factors: int = int(os.getenv("ALS_FACTORS", "64"))
    regularization: float = float(os.getenv("ALS_REGULARIZATION", "0.1"))
    iterations: int = int(os.getenv("ALS_ITERATIONS", "20"))
    alpha: float = float(os.getenv("ALS_ALPHA", "40"))
    eval_metric: str = os.getenv("ALS_EVAL_METRIC", "hit_rate")


@dataclass
class Config:
    """Main configuration."""
    database: DatabaseConfig
    comet: CometConfig
    model: ModelConfig

    # Confidence weights for different interaction types
    confidence_weights: dict = None

    def __post_init__(self):
        if self.confidence_weights is None:
            # Gradient reflects increasing purchase intent, matching
            # the original matrix_factorization_recommender methodology.
            self.confidence_weights = {
                "view": 1.0,
                "wishlist": 2.0,
                "add_to_cart": 3.0,
                "purchase": 5.0,
            }


def get_config() -> Config:
    """Get the application configuration."""
    return Config(
        database=DatabaseConfig(),
        comet=CometConfig(),
        model=ModelConfig(),
    )
