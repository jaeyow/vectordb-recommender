"""Data loader for AWS Retail Demo Store dataset."""

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def load_interactions(data_dir: str = "data") -> pd.DataFrame:
    """
    Load user-item interactions from the dataset.

    Args:
        data_dir: Directory containing the data files

    Returns:
        DataFrame with columns: user_id, item_id, event_type, timestamp
    """
    interactions_path = Path(data_dir) / "interactions.csv"

    if not interactions_path.exists():
        raise FileNotFoundError(
            f"Interactions file not found at {interactions_path}. "
            "Run scripts/download_data.py first."
        )

    df = pd.read_csv(interactions_path)

    # Ensure required columns exist
    required_cols = ["user_id", "item_id", "event_type"]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def load_products(data_dir: str = "data") -> pd.DataFrame:
    """
    Load product catalog.

    Args:
        data_dir: Directory containing the data files

    Returns:
        DataFrame with product information
    """
    products_path = Path(data_dir) / "products.csv"

    if not products_path.exists():
        raise FileNotFoundError(
            f"Products file not found at {products_path}. "
            "Run scripts/download_data.py first."
        )

    return pd.read_csv(products_path)


def create_user_item_mappings(
    interactions: pd.DataFrame,
) -> Tuple[dict, dict, dict, dict]:
    """
    Create mappings between original IDs and matrix indices.

    Args:
        interactions: DataFrame with user_id and item_id columns

    Returns:
        Tuple of (user_to_idx, idx_to_user, item_to_idx, idx_to_item)
    """
    unique_users = interactions["user_id"].unique()
    unique_items = interactions["item_id"].unique()

    user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
    idx_to_user = {idx: user for user, idx in user_to_idx.items()}

    item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
    idx_to_item = {idx: item for item, idx in item_to_idx.items()}

    return user_to_idx, idx_to_user, item_to_idx, idx_to_item


def build_interaction_matrix(
    interactions: pd.DataFrame,
    user_to_idx: dict,
    item_to_idx: dict,
    confidence_weights: dict,
) -> csr_matrix:
    """
    Build a sparse user-item interaction matrix with confidence weights.

    The confidence for each interaction is calculated based on the event type.
    Multiple interactions of the same type are aggregated.

    Args:
        interactions: DataFrame with user_id, item_id, event_type
        user_to_idx: Mapping from user IDs to matrix indices
        item_to_idx: Mapping from item IDs to matrix indices
        confidence_weights: Dict mapping event_type to confidence value

    Returns:
        Sparse CSR matrix of shape (n_users, n_items)
    """
    n_users = len(user_to_idx)
    n_items = len(item_to_idx)

    # Map IDs to indices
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


def train_test_split(
    matrix: csr_matrix, test_fraction: float = 0.2, random_state: int = 42
) -> Tuple[csr_matrix, csr_matrix]:
    """
    Split interaction matrix into train and test sets.

    Randomly masks a fraction of non-zero entries for testing.

    Args:
        matrix: Full interaction matrix
        test_fraction: Fraction of interactions to hold out
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_matrix, test_matrix)
    """
    np.random.seed(random_state)

    # Get non-zero entries
    rows, cols = matrix.nonzero()
    data = np.array(matrix[rows, cols]).flatten()

    # Randomly select entries for test set
    n_interactions = len(rows)
    n_test = int(n_interactions * test_fraction)

    test_indices = np.random.choice(n_interactions, size=n_test, replace=False)
    train_mask = np.ones(n_interactions, dtype=bool)
    train_mask[test_indices] = False

    # Build train matrix
    train_matrix = csr_matrix(
        (data[train_mask], (rows[train_mask], cols[train_mask])),
        shape=matrix.shape,
    )

    # Build test matrix
    test_matrix = csr_matrix(
        (data[~train_mask], (rows[~train_mask], cols[~train_mask])),
        shape=matrix.shape,
    )

    return train_matrix, test_matrix


def save_mappings(
    user_to_idx: dict,
    idx_to_user: dict,
    item_to_idx: dict,
    idx_to_item: dict,
    output_dir: str = "data",
) -> None:
    """Save ID mappings to JSON files for later use."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Convert keys to strings for JSON serialization
    mappings = {
        "user_to_idx": {str(k): v for k, v in user_to_idx.items()},
        "idx_to_user": {str(k): str(v) for k, v in idx_to_user.items()},
        "item_to_idx": {str(k): v for k, v in item_to_idx.items()},
        "idx_to_item": {str(k): str(v) for k, v in idx_to_item.items()},
    }

    with open(output_path / "mappings.json", "w") as f:
        json.dump(mappings, f, indent=2)


def load_mappings(data_dir: str = "data") -> Tuple[dict, dict, dict, dict]:
    """Load ID mappings from JSON file."""
    mappings_path = Path(data_dir) / "mappings.json"

    with open(mappings_path, "r") as f:
        mappings = json.load(f)

    # Convert string keys back to appropriate types
    user_to_idx = {k: v for k, v in mappings["user_to_idx"].items()}
    idx_to_user = {int(k): v for k, v in mappings["idx_to_user"].items()}
    item_to_idx = {k: v for k, v in mappings["item_to_idx"].items()}
    idx_to_item = {int(k): v for k, v in mappings["idx_to_item"].items()}

    return user_to_idx, idx_to_user, item_to_idx, idx_to_item
