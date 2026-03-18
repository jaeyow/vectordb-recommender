"""Model training and evaluation for the recommender system."""

from typing import List, Tuple

import numpy as np
from implicit.als import AlternatingLeastSquares
from implicit.evaluation import mean_average_precision_at_k
from scipy.sparse import csr_matrix


def train_als_model(
    train_matrix: csr_matrix,
    factors: int = 64,
    regularization: float = 0.01,
    iterations: int = 20,
    random_state: int = 42,
) -> AlternatingLeastSquares:
    """
    Train an ALS model for collaborative filtering.

    Args:
        train_matrix: Sparse user-item interaction matrix
        factors: Number of latent factors (embedding dimension)
        regularization: L2 regularization parameter
        iterations: Number of ALS iterations
        random_state: Random seed for reproducibility

    Returns:
        Trained ALS model
    """
    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=random_state,
        use_gpu=False,  # Set to True if GPU available
    )

    # Train the model (implicit expects item-user matrix)
    model.fit(train_matrix.T)

    return model


def evaluate_model(
    model: AlternatingLeastSquares,
    train_matrix: csr_matrix,
    test_matrix: csr_matrix,
    k_values: List[int] = None,
) -> dict:
    """
    Evaluate the model using Mean Average Precision at K.

    Args:
        model: Trained ALS model
        train_matrix: Training interaction matrix
        test_matrix: Test interaction matrix (held-out interactions)
        k_values: List of K values to evaluate

    Returns:
        Dictionary of metrics
    """
    if k_values is None:
        k_values = [5, 10, 20]

    metrics = {}

    for k in k_values:
        # Calculate MAP@K
        map_k = mean_average_precision_at_k(
            model,
            train_matrix.T,  # item-user format
            test_matrix.T,
            K=k,
            num_threads=4,
        )
        metrics[f"map@{k}"] = float(map_k)

    return metrics


def get_user_embeddings(model: AlternatingLeastSquares) -> np.ndarray:
    """
    Extract user embeddings from the trained model.

    Args:
        model: Trained ALS model

    Returns:
        User factors as numpy array of shape (n_users, factors)
    """
    return model.user_factors


def get_item_embeddings(model: AlternatingLeastSquares) -> np.ndarray:
    """
    Extract item embeddings from the trained model.

    Args:
        model: Trained ALS model

    Returns:
        Item factors as numpy array of shape (n_items, factors)
    """
    return model.item_factors


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """
    Normalize embeddings to unit length for cosine/inner product similarity.

    Args:
        embeddings: Array of shape (n, factors)

    Returns:
        Normalized embeddings
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    # Avoid division by zero
    norms = np.where(norms == 0, 1, norms)
    return embeddings / norms


def get_similar_items(
    model: AlternatingLeastSquares,
    item_idx: int,
    n: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get similar items for a given item.

    Args:
        model: Trained ALS model
        item_idx: Index of the item
        n: Number of similar items to return

    Returns:
        Tuple of (item_indices, scores)
    """
    similar_items, scores = model.similar_items(item_idx, N=n)
    return similar_items, scores


def get_user_recommendations(
    model: AlternatingLeastSquares,
    user_idx: int,
    user_items: csr_matrix,
    n: int = 10,
    filter_already_liked: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get recommendations for a user.

    Args:
        model: Trained ALS model
        user_idx: Index of the user
        user_items: User-item interaction matrix
        n: Number of recommendations
        filter_already_liked: Whether to filter out items the user already interacted with

    Returns:
        Tuple of (item_indices, scores)
    """
    recommendations, scores = model.recommend(
        user_idx,
        user_items[user_idx],
        N=n,
        filter_already_liked_items=filter_already_liked,
    )
    return recommendations, scores
