#!/usr/bin/env python
"""Download AWS Retail Demo Store data for the recommender system."""

import os
import random
from pathlib import Path

import pandas as pd

# Data directory
DATA_DIR = Path(__file__).parent.parent / "data"


def generate_synthetic_data(
    n_users: int = 10000,
    n_items: int = 500,
    n_interactions: int = 100000,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic retail interaction data.

    This mimics the AWS Retail Demo Store data structure.

    Args:
        n_users: Number of users
        n_items: Number of products
        n_interactions: Number of total interactions
        random_seed: Random seed for reproducibility

    Returns:
        Tuple of (interactions_df, products_df)
    """
    random.seed(random_seed)

    # Event types with their relative frequencies
    event_types = {
        "view": 0.6,        # 60% of events are views
        "add_to_cart": 0.2, # 20% are add to cart
        "purchase": 0.1,    # 10% are purchases
        "wishlist": 0.1,    # 10% are wishlist adds
    }

    # Generate product catalog
    categories = [
        "electronics", "clothing", "home", "sports", "books",
        "toys", "beauty", "food", "automotive", "garden"
    ]

    products = []
    for i in range(n_items):
        product = {
            "item_id": f"product_{i}",
            "name": f"Product {i}",
            "category": random.choice(categories),
            "price": round(random.uniform(9.99, 499.99), 2),
            "description": f"This is a great product {i} for your needs.",
        }
        products.append(product)

    products_df = pd.DataFrame(products)

    # Generate user interactions
    # Create user preference profiles (some users prefer certain categories)
    user_preferences = {}
    for user_id in range(n_users):
        # Each user has 2-4 preferred categories
        preferred = random.sample(categories, random.randint(2, 4))
        user_preferences[f"user_{user_id}"] = preferred

    # Map items to categories for preference-based sampling
    item_categories = {row["item_id"]: row["category"] for _, row in products_df.iterrows()}
    category_items = {}
    for item_id, cat in item_categories.items():
        if cat not in category_items:
            category_items[cat] = []
        category_items[cat].append(item_id)

    interactions = []
    for _ in range(n_interactions):
        user_id = f"user_{random.randint(0, n_users - 1)}"

        # 70% chance to pick from preferred categories
        if random.random() < 0.7:
            preferred_cats = user_preferences[user_id]
            category = random.choice(preferred_cats)
            if category in category_items:
                item_id = random.choice(category_items[category])
            else:
                item_id = f"product_{random.randint(0, n_items - 1)}"
        else:
            item_id = f"product_{random.randint(0, n_items - 1)}"

        # Select event type based on distribution
        event_type = random.choices(
            list(event_types.keys()),
            weights=list(event_types.values()),
        )[0]

        interaction = {
            "user_id": user_id,
            "item_id": item_id,
            "event_type": event_type,
            "timestamp": pd.Timestamp.now() - pd.Timedelta(days=random.randint(0, 365)),
        }
        interactions.append(interaction)

    interactions_df = pd.DataFrame(interactions)

    return interactions_df, products_df


def download_retail_demo_store_data():
    """
    Download data from AWS Retail Demo Store.

    For simplicity, we generate synthetic data that mimics the structure.
    In a real scenario, you would download from:
    https://github.com/aws-samples/retail-demo-store
    """
    print("Generating synthetic retail data (mimicking AWS Retail Demo Store)...")
    print("For production, replace with actual Retail Demo Store data download.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Generate data
    interactions_df, products_df = generate_synthetic_data(
        n_users=10000,
        n_items=500,
        n_interactions=100000,
    )

    # Save to CSV
    interactions_path = DATA_DIR / "interactions.csv"
    products_path = DATA_DIR / "products.csv"

    interactions_df.to_csv(interactions_path, index=False)
    products_df.to_csv(products_path, index=False)

    print(f"Saved {len(interactions_df)} interactions to {interactions_path}")
    print(f"Saved {len(products_df)} products to {products_path}")

    # Print summary statistics
    print("\nData Summary:")
    print(f"  Users: {interactions_df['user_id'].nunique()}")
    print(f"  Items: {interactions_df['item_id'].nunique()}")
    print(f"  Interactions: {len(interactions_df)}")
    print(f"\nEvent type distribution:")
    print(interactions_df["event_type"].value_counts(normalize=True).to_string())


if __name__ == "__main__":
    download_retail_demo_store_data()
