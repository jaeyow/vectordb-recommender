"""Metaflow pipeline for training the recommender system."""

import json
import os
from pathlib import Path

from comet_ml import ExistingExperiment, Experiment
from metaflow import FlowSpec, Parameter, step

from config import get_config
from data_loader import (
    build_interaction_matrix,
    create_user_item_mappings,
    load_interactions,
    save_mappings,
    train_test_split,
)
from embeddings import (
    get_connection,
    get_embedding_stats,
    init_database,
    store_item_embeddings,
    store_user_embeddings,
)
from model import (
    evaluate_model,
    get_item_embeddings,
    get_user_embeddings,
    normalize_embeddings,
    train_als_model,
)


class RecommenderTrainingFlow(FlowSpec):
    """
    Metaflow pipeline for training a collaborative filtering recommender
    and storing embeddings in pgvector.

    Steps:
    1. Load interaction data from AWS Retail Demo Store
    2. Build sparse user-item matrix with confidence weights
    3. Train ALS model using Implicit library
    4. Evaluate using MAP@K
    5. Store normalized embeddings in PostgreSQL with pgvector
    """

    # Parameters
    factors = Parameter(
        "factors",
        help="Number of latent factors (embedding dimension)",
        default=int(os.getenv("ALS_FACTORS", "200")),
    )

    regularization = Parameter(
        "regularization",
        help="L2 regularization parameter",
        default=float(os.getenv("ALS_REGULARIZATION", "0.1")),
    )

    iterations = Parameter(
        "iterations",
        help="Number of ALS iterations",
        default=int(os.getenv("ALS_ITERATIONS", "100")),
    )

    alpha = Parameter(
        "alpha",
        help="Confidence scaling factor for ALS (Hu et al.: c_ui = 1 + alpha * r_ui)",
        default=float(os.getenv("ALS_ALPHA", "40.0")),
    )

    eval_metric = Parameter(
        "eval_metric",
        help="Evaluation metric: 'map' for MAP@K (rank-sensitive) or 'hit_rate' for Hit Rate@K (rank-agnostic)",
        default=os.getenv("ALS_EVAL_METRIC", "hit_rate"),
    )

    test_fraction = Parameter(
        "test_fraction",
        help="Fraction of interactions to hold out for testing",
        default=0.2,
    )

    data_dir = Parameter(
        "data_dir",
        help="Directory containing the data files",
        default="data",
    )

    def _get_experiment(self):
        """Reconnect to the Comet experiment for this run, or None if not configured."""
        if not self.comet_experiment_key:
            return None
        return ExistingExperiment(
            api_key=self.config.comet.api_key,
            previous_experiment=self.comet_experiment_key,
        )

    @step
    def start(self):
        """Initialize configuration and Comet experiment."""
        self.config = get_config()

        # Initialize Comet experiment — store only the key, not the object (unpicklable)
        if self.config.comet.api_key:
            experiment = Experiment(
                api_key=self.config.comet.api_key,
                project_name=self.config.comet.project_name,
                workspace=self.config.comet.workspace,
            )
            experiment.set_name("recommender-training")

            # Log parameters
            experiment.log_parameters({
                "factors": self.factors,
                "regularization": self.regularization,
                "iterations": self.iterations,
                "alpha": self.alpha,
                "test_fraction": self.test_fraction,
            })

            self.comet_experiment_key = experiment.get_key()
            experiment.flush()
        else:
            self.comet_experiment_key = None
            print("Warning: Comet API key not set, skipping experiment tracking")

        print(f"Starting training pipeline with {self.factors} factors")
        self.next(self.load_data)

    @step
    def load_data(self):
        """Load interaction data from the dataset."""
        print(f"Loading data from {self.data_dir}")

        self.interactions = load_interactions(self.data_dir)

        print(f"Loaded {len(self.interactions)} interactions")
        print(f"Unique users: {self.interactions['user_id'].nunique()}")
        print(f"Unique items: {self.interactions['item_id'].nunique()}")

        # Log to Comet
        experiment = self._get_experiment()
        if experiment:
            experiment.log_metrics({
                "n_interactions": len(self.interactions),
                "n_users": self.interactions["user_id"].nunique(),
                "n_items": self.interactions["item_id"].nunique(),
            })
            experiment.flush()

        self.next(self.prepare_matrix)

    @step
    def prepare_matrix(self):
        """Build sparse user-item interaction matrix."""
        print("Creating user-item mappings")

        # Create ID mappings
        (
            self.user_to_idx,
            self.idx_to_user,
            self.item_to_idx,
            self.idx_to_item,
        ) = create_user_item_mappings(self.interactions)

        # Save mappings for later use
        save_mappings(
            self.user_to_idx,
            self.idx_to_user,
            self.item_to_idx,
            self.idx_to_item,
            self.data_dir,
        )

        print("Building interaction matrix")

        # Build sparse matrix with confidence weights
        self.full_matrix = build_interaction_matrix(
            self.interactions,
            self.user_to_idx,
            self.item_to_idx,
            self.config.confidence_weights,
        )

        print(f"Matrix shape: {self.full_matrix.shape}")
        print(f"Non-zero entries: {self.full_matrix.nnz}")

        # Calculate sparsity
        total_entries = self.full_matrix.shape[0] * self.full_matrix.shape[1]
        sparsity = 1 - (self.full_matrix.nnz / total_entries)
        print(f"Sparsity: {sparsity:.4%}")

        # Split into train/test
        print(f"Splitting data (test fraction: {self.test_fraction})")
        self.train_matrix, self.test_dict = train_test_split(
            self.full_matrix,
            test_fraction=self.test_fraction,
        )

        print(f"Train interactions: {self.train_matrix.nnz}")
        print(f"Users with held-out items: {len(self.test_dict)}")

        experiment = self._get_experiment()
        if experiment:
            experiment.log_metrics({
                "matrix_sparsity": sparsity,
                "train_interactions": self.train_matrix.nnz,
                "n_test_users": len(self.test_dict),
            })
            experiment.flush()

        self.next(self.train_model)

    @step
    def train_model(self):
        """Train ALS model."""
        print(f"Training ALS model with {self.factors} factors")

        self.model = train_als_model(
            self.train_matrix,
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            alpha=self.alpha,
        )

        print("Model training complete")

        self.next(self.evaluate)

    @step
    def evaluate(self):
        """Evaluate model using hit rate or MAP@K."""
        print("Evaluating model")
        self.metrics = evaluate_model(
            self.model,
            self.train_matrix,
            self.test_dict,
            k_values=[5, 10, 20],
            metric=self.eval_metric,
        )

        for metric, value in self.metrics.items():
            print(f"{metric}: {value:.4f}")

        experiment = self._get_experiment()
        if experiment:
            experiment.log_metrics(self.metrics)
            experiment.flush()

        self.next(self.store_embeddings)

    @step
    def store_embeddings(self):
        """Extract embeddings and store in pgvector."""
        print("Extracting embeddings from model")

        # Get ALS embeddings
        user_embeddings = get_user_embeddings(self.model)
        item_embeddings = get_item_embeddings(self.model)

        print(f"User embeddings shape: {user_embeddings.shape}")
        print(f"Item embeddings shape: {item_embeddings.shape}")

        # Normalize for inner product similarity
        print("Normalizing embeddings")
        user_embeddings_norm = normalize_embeddings(user_embeddings)
        item_embeddings_norm = normalize_embeddings(item_embeddings)

        # Connect to database and store
        print("Connecting to database")
        conn = get_connection(self.config.database.url)

        print("Initializing database schema")
        init_database(conn, embedding_dim=self.factors)

        print("Storing user embeddings")
        store_user_embeddings(conn, user_embeddings_norm, self.idx_to_user)

        print("Storing item embeddings")
        store_item_embeddings(conn, item_embeddings_norm, self.idx_to_item)

        # Get stats
        stats = get_embedding_stats(conn)
        print(f"Stored {stats['n_users']} user embeddings")
        print(f"Stored {stats['n_items']} item embeddings")

        experiment = self._get_experiment()
        if experiment:
            experiment.log_metrics(stats)
            experiment.flush()

        conn.close()

        self.next(self.end)

    @step
    def end(self):
        """Finalize and log results."""
        print("Training pipeline complete!")
        print(f"Final metrics: {self.metrics}")

        # Log model to Comet
        experiment = self._get_experiment()
        if experiment:
            # Save model info as JSON
            model_info = {
                "factors": self.factors,
                "regularization": self.regularization,
                "iterations": self.iterations,
                "alpha": self.alpha,
                "n_users": len(self.idx_to_user),
                "n_items": len(self.idx_to_item),
                "metrics": self.metrics,
            }

            model_info_path = Path(self.data_dir) / "model_info.json"
            with open(model_info_path, "w") as f:
                json.dump(model_info, f, indent=2)

            experiment.log_asset(str(model_info_path), "model_info.json")
            experiment.end()

            print("Experiment logged to Comet ML")


if __name__ == "__main__":
    RecommenderTrainingFlow()
