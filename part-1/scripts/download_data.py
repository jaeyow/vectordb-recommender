#!/usr/bin/env python
"""Download AWS Retail Demo Store data for the recommender system."""

import random
from pathlib import Path

import numpy as np
import pandas as pd

# Data directory
DATA_DIR = Path(__file__).parent.parent / "data"


def generate_synthetic_data(
    n_users: int = 100000,
    n_items: int = 2465,
    n_interactions: int = 2000000,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic retail interaction data at the scale of the AWS Retail Demo Store.

    Generates realistic collaborative filtering signal by combining:
    - Power-law item popularity (a small number of items dominate interactions)
    - Per-user item affinity scores (users have graded preferences, not just category buckets)
    - Realistic event-type distribution

    Args:
        n_users: Number of users
        n_items: Number of products
        n_interactions: Number of total interactions
        random_seed: Random seed for reproducibility

    Returns:
        Tuple of (interactions_df, products_df)
    """
    rng = np.random.default_rng(random_seed)
    random.seed(random_seed)

    categories = [
        "electronics", "clothing", "home", "sports", "books",
        "toys", "beauty", "food", "automotive", "garden",
    ]

    # --- Product catalog ---
    products = []
    item_categories = []
    for i in range(n_items):
        cat = random.choice(categories)
        item_categories.append(cat)
        products.append({
            "item_id": f"product_{i}",
            "name": f"Product {i}",
            "category": cat,
            "price": round(random.uniform(9.99, 499.99), 2),
            "description": f"Product {i} for your needs.",
        })
    products_df = pd.DataFrame(products)

    # --- Item popularity: gentle power-law so all items get coverage ---
    # Exponent 0.6 gives ~80:1 ratio between most and least popular item,
    # ensuring all 2,465 items appear in interactions while still having
    # a realistic long-tail distribution.
    ranks = np.arange(1, n_items + 1, dtype=float)
    item_popularity = 1.0 / (ranks ** 0.6)
    item_popularity /= item_popularity.sum()

    # --- User profiles: each user has a soft affinity per category ---
    # Sample a Dirichlet per user so preferences sum to 1 but vary smoothly.
    n_cats = len(categories)
    # Concentration < 1 → sparse preferences (users tend to like a few categories)
    user_cat_affinity = rng.dirichlet(np.full(n_cats, 0.3), size=n_users)  # (n_users, n_cats)

    cat_to_idx = {c: i for i, c in enumerate(categories)}
    item_cat_idx = np.array([cat_to_idx[c] for c in item_categories])  # (n_items,)

    # Pre-compute per-user item weights: combine global popularity with category affinity
    # This creates genuine collaborative signal — users with similar category profiles
    # will converge on the same popular items, giving ALS something to learn.
    # We work in chunks to avoid materialising the full (n_users × n_items) matrix.
    CHUNK = 5000
    event_types = ["view", "add_to_cart", "purchase", "wishlist"]
    event_weights = [0.6, 0.2, 0.1, 0.1]

    # Item-level affinity: each user has 15-30 "favourite" items they interact with heavily.
    # 75% of a user's interactions come from favourites, 25% from category+popularity.
    # This creates the user-item co-occurrence patterns that ALS learns best from.
    N_FAVOURITES_MIN = 15
    N_FAVOURITES_MAX = 30
    FAVOURITE_FRACTION = 0.75

    interactions = []
    interactions_per_user = n_interactions // n_users
    remainder = n_interactions - interactions_per_user * n_users

    for start in range(0, n_users, CHUNK):
        end = min(start + CHUNK, n_users)
        chunk_users = np.arange(start, end)
        chunk_affinity = user_cat_affinity[start:end]  # (chunk, n_cats)

        # Per-item weight for this chunk of users: (chunk, n_items)
        cat_weights_per_item = chunk_affinity[:, item_cat_idx]  # (chunk, n_items)
        combined = cat_weights_per_item * item_popularity[np.newaxis, :]  # broadcast
        # Normalise each user's distribution
        row_sums = combined.sum(axis=1, keepdims=True)
        combined /= row_sums

        for local_idx, user_idx in enumerate(chunk_users):
            n = interactions_per_user + (1 if user_idx < remainder else 0)
            if n == 0:
                continue

            item_probs = combined[local_idx]

            # Sample a sparse set of favourite items drawn from this user's category-weighted
            # distribution, then boost them so they dominate the user's interaction history.
            n_favs = int(rng.integers(N_FAVOURITES_MIN, N_FAVOURITES_MAX + 1))
            favourite_items = rng.choice(n_items, size=n_favs, replace=False, p=item_probs)

            # Build a blended distribution: 75% mass on favourites (uniform over them),
            # 25% mass from the category+popularity background distribution.
            fav_probs = np.zeros(n_items)
            fav_probs[favourite_items] = 1.0 / n_favs
            blended = FAVOURITE_FRACTION * fav_probs + (1 - FAVOURITE_FRACTION) * item_probs
            blended /= blended.sum()  # re-normalise for floating-point safety

            chosen_items = rng.choice(n_items, size=n, p=blended)
            chosen_events = rng.choice(event_types, size=n, p=event_weights)

            for item_idx, event in zip(chosen_items, chosen_events):
                interactions.append({
                    "user_id": f"user_{user_idx}",
                    "item_id": f"product_{item_idx}",
                    "event_type": event,
                    "timestamp": pd.Timestamp.now() - pd.Timedelta(days=int(rng.integers(0, 365))),
                })

    interactions_df = pd.DataFrame(interactions)
    return interactions_df, products_df


def download_retail_demo_store_data():
    """
    Generate synthetic data at the scale of the AWS Retail Demo Store dataset
    (100K users, 2,465 items, 800K interactions) with realistic collaborative
    filtering signal.

    To use the real dataset instead, download from:
    https://github.com/aws-samples/retail-demo-store
    """
    print("Generating synthetic retail data...")
    print("(100K users, 2,465 items, 2M interactions — ~20 interactions/user)")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    interactions_df, products_df = generate_synthetic_data()

    interactions_path = DATA_DIR / "interactions.csv"
    products_path = DATA_DIR / "products.csv"

    interactions_df.to_csv(interactions_path, index=False)
    products_df.to_csv(products_path, index=False)

    n_users = interactions_df['user_id'].nunique()
    n_items = interactions_df['item_id'].nunique()
    avg_per_user = len(interactions_df) / n_users

    print(f"\nSaved {len(interactions_df)} interactions to {interactions_path}")
    print(f"Saved {len(products_df)} products to {products_path}")
    print("\nData Summary:")
    print(f"  Users: {n_users}")
    print(f"  Items: {n_items}")
    print(f"  Interactions: {len(interactions_df)}")
    print(f"  Avg interactions/user: {avg_per_user:.1f}")
    print("\nEvent type distribution:")
    print(interactions_df["event_type"].value_counts(normalize=True).to_string())


if __name__ == "__main__":
    download_retail_demo_store_data()
