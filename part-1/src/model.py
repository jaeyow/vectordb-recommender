"""Model training and evaluation for the recommender system."""

from typing import List, Tuple

import numpy as np
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix


def train_als_model(
    train_matrix: csr_matrix,
    factors: int = 64,
    regularization: float = 0.1,
    iterations: int = 20,
    alpha: float = 40,
    random_state: int = 42,
) -> AlternatingLeastSquares:
    """
    Train an ALS model for collaborative filtering.

    Args:
        train_matrix: Sparse user-item interaction matrix
        factors: Number of latent factors (embedding dimension)
        regularization: L2 regularization parameter
        iterations: Number of ALS iterations
        alpha: Confidence scaling factor (Hu et al. formula: c_ui = 1 + alpha * r_ui)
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

    # Apply Hu et al. confidence formula: c_ui = 1 + alpha * r_ui
    # This amplifies the signal between interaction types (view=1 vs purchase=5)
    # rather than treating them as near-equal preferences.
    # Must operate on .data directly — scipy sparse doesn't support scalar addition.
    confidence_matrix = (alpha * train_matrix).copy()
    confidence_matrix.data += 1
    model.fit(confidence_matrix)

    return model


def _average_precision_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """Compute average precision at K for a single user.

    Standard AP@K: denominator is min(|relevant|, k), so a user with one held-out
    item that appears at rank 1 scores 1.0, and missing it entirely scores 0.0.
    """
    if not relevant:
        return 0.0
    hits, score = 0, 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(relevant), k)


def _hit_rate_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """Compute hit rate at K for a single user.

    Returns 1.0 if any relevant item appears anywhere in the top-K recommendations,
    0.0 otherwise. Order within the top-K does not matter.
    """
    if not relevant:
        return 0.0
    return 1.0 if any(item in relevant for item in recommended[:k]) else 0.0


def evaluate_model(
    model: AlternatingLeastSquares,
    train_matrix: csr_matrix,
    test_dict: dict,
    k_values: List[int] = None,
    metric: str = "map",
) -> dict:
    """
    Evaluate recommendation quality using held-out MAP@K or Hit Rate@K.

    Args:
        model: Trained ALS model
        train_matrix: Masked training interaction matrix (used to filter seen items)
        test_dict: Map of user_idx -> set of held-out item indices (ground truth)
        k_values: List of K values to evaluate at
        metric: "map" for MAP@K (rank-sensitive) or "hit_rate" for Hit Rate@K (rank-agnostic)

    Returns:
        Dictionary of metric@K scores
    """
    if k_values is None:
        k_values = [5, 10, 20]

    scores = {k: [] for k in k_values}
    score_fn = _hit_rate_at_k if metric == "hit_rate" else _average_precision_at_k
    all_user_ids = np.array(list(test_dict.keys()))

    all_recommended, _ = model.recommend(
        all_user_ids,
        train_matrix[all_user_ids],
        N=max(k_values),
        filter_already_liked_items=True,
    )

    for i, user_idx in enumerate(all_user_ids):
        relevant = test_dict[user_idx]
        recommended = all_recommended[i]
        for k in k_values:
            scores[k].append(score_fn(recommended, relevant, k))

    prefix = "hit_rate" if metric == "hit_rate" else "map"
    return {f"{prefix}@{k}": float(np.mean(scores[k])) if scores[k] else 0.0 for k in k_values}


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
