import numpy as np
import xgboost as xgb
from typing import List
import math
import os

n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))


class SinusoidalTimeEmbeddingNumpy:
    """Numpy implementation of sinusoidal time embedding"""
    def __init__(self, dim=128, max_period=10000):
        self.dim = dim
        half_dim = dim // 2
        freq = np.exp(
            -math.log(max_period) * np.arange(0, half_dim, dtype=np.float32) / half_dim
        )
        self.freq = freq

    def __call__(self, t):
        """
        Args:
            t: scalar or array of shape [N,] or [N, 1]
        Returns:
            embeddings: [N, dim]
        """
        t = np.atleast_1d(t).reshape(-1, 1)  # [N, 1]
        args = t * self.freq[np.newaxis, :]  # [N, half_dim]
        return np.concatenate([np.sin(args), np.cos(args)], axis=-1)  # [N, dim]


class FlowMatchingXGBoost:
    """
    XGBoost-based Flow Matching for anomaly detection.
    Instead of using a single MLP, uses one XGBoost regressor per output dimension.
    """
    def __init__(self, input_dim: int, time_embed_dim: int = 128,
                 n_estimators: int = 800, max_depth: int = 6,
                 learning_rate: float = 0.05, subsample: float = 0.8,
                 colsample_bytree: float = 0.8, random_state: int = 42):
        """
        Args:
            input_dim: Dimension of input data
            time_embed_dim: Dimension of time embedding
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: XGBoost learning rate
            subsample: Subsample ratio for training
            colsample_bytree: Subsample ratio of columns for each tree
            random_state: Random seed
        """
        self.input_dim = input_dim
        self.time_embed_dim = time_embed_dim
        self.time_embedding = SinusoidalTimeEmbeddingNumpy(dim=time_embed_dim)

        # XGBoost hyperparameters
        self.xgb_params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'random_state': random_state,
            'objective': 'reg:squarederror',
            'tree_method': 'hist',
            'verbosity': 0,
            'n_jobs': n_cpus
        }

        # One XGBoost regressor per output dimension
        self.regressors: List[xgb.XGBRegressor] = []

    def _prepare_features(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Concatenate input x with time embedding.

        Args:
            x: [N, input_dim]
            t: [N,] or [N, 1]
        Returns:
            features: [N, input_dim + time_embed_dim]
        """
        t_emb = self.time_embedding(t)  # [N, time_embed_dim]
        return np.concatenate([x, t_emb], axis=1)  # [N, input_dim + time_embed_dim]

    def fit(self, X_train: np.ndarray, epochs: int = 100, batch_size: int = 64):
        """
        Train the XGBoost-based flow matching model.

        Args:
            X_train: Training data [N, input_dim]
            epochs: Number of training epochs (for compatibility with MLP version)
            batch_size: Batch size (not used in XGBoost, kept for API compatibility)
        """
        n_samples = X_train.shape[0]

        # Initialize regressors
        self.regressors = []
        for i in range(self.input_dim):
            self.regressors.append(xgb.XGBRegressor(**self.xgb_params))

        # For XGBoost, we can train on a larger synthetic dataset by sampling t multiple times
        # This simulates the epoch behavior of neural networks
        samples_per_epoch = n_samples
        total_samples = samples_per_epoch * epochs

        # Generate random time values
        t_samples = np.random.rand(total_samples, 1)

        # Repeat X_train to match the number of time samples
        X_repeated = np.tile(X_train, (epochs, 1))

        # Prepare features: [X, time_embedding(t)]
        X_features = self._prepare_features(X_repeated, t_samples)

        # Target: dx/dt = -x (for contraction dynamics)
        # We want to learn f(x, t) ≈ -x
        y_target = -X_repeated  # [total_samples, input_dim]

        # Train one regressor per output dimension
        for i in range(self.input_dim):
            self.regressors[i].fit(X_features, y_target[:, i])

    def predict(self, X: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Predict f(x, t) for given inputs and time.

        Args:
            X: Input data [N, input_dim]
            t: Time values [N,] or [N, 1]
        Returns:
            f_xt: Predicted flow vectors [N, input_dim]
        """
        X_features = self._prepare_features(X, t)

        # Predict each dimension
        predictions = np.zeros((X.shape[0], self.input_dim))
        for i in range(self.input_dim):
            predictions[:, i] = self.regressors[i].predict(X_features)

        return predictions


class TCCMXGBoost:
    """
    TCCM (Time-Conditioned Contraction Matching) using XGBoost regressors.
    Scikit-learn style API for anomaly detection.
    """
    def __init__(self, n_features: int, epochs: int = 100,
                 learning_rate: float = 0.05, batch_size: int = 64,
                 n_estimators: int = 800, max_depth: int = 6,
                 subsample: float = 0.8, colsample_bytree: float = 0.8,
                 random_state: int = 42):
        """
        Args:
            n_features: Number of input features
            epochs: Number of training epochs (controls how many times data is resampled with different t)
            learning_rate: XGBoost learning rate
            batch_size: Batch size (kept for API compatibility, not used in XGBoost)
            n_estimators: Number of boosting rounds for each XGBoost regressor
            max_depth: Maximum tree depth
            subsample: Subsample ratio for training
            colsample_bytree: Subsample ratio of columns for each tree
            random_state: Random seed for reproducibility
        """
        self.epochs = epochs
        self.lr = learning_rate
        self.batch_size = batch_size
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

        self.model = FlowMatchingXGBoost(
            input_dim=n_features,
            time_embed_dim=128,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state
        )

    def fit(self, X_train: np.ndarray):
        """
        Train the TCCM-XGBoost model on normal data.

        Args:
            X_train: Training data [N, n_features], assumed to be normal samples
        """
        self.model.fit(X_train, epochs=self.epochs, batch_size=self.batch_size)

    def decision_function(self, X_test: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores for test data.

        Args:
            X_test: Test data [N, n_features]
        Returns:
            anomaly_scores: Anomaly scores [N,], higher means more anomalous
        """
        # Set t = 1 for inference (evaluate at final time)
        t = np.ones(X_test.shape[0])

        # Predict f(x, 1)
        f_xt = self.model.predict(X_test, t)

        # Anomaly score: ||f(x, 1) + x||_2
        # For normal data: f(x, 1) ≈ -x, so f(x, 1) + x ≈ 0
        # For anomalies: f(x, 1) + x will have large norm
        anomaly_scores = np.linalg.norm(f_xt + X_test, axis=1)

        return anomaly_scores


def determine_TCCM_XGBoost_hyperparameters(dataset_name_raw: str) -> dict:
    """
    Determine hyperparameters for TCCM-XGBoost based on dataset.

    For now, we use a simplified heuristic:
    - Small datasets: More boosting rounds, smaller learning rate
    - Large datasets: Fewer boosting rounds, larger learning rate

    Args:
        dataset_name_raw: Name of the dataset
    Returns:
        Dictionary of hyperparameters
    """
    dataset_name = dataset_name_raw.lower()

    # Default parameters
    params = {
        'epochs': 100,  # How many times to resample data with different t values
        'learning_rate': 0.05,
        'batch_size': 64,  # Not used but kept for API compatibility
        'n_estimators': 800,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8
    }

    # Adjust for specific datasets based on size/complexity
    # Small datasets: more epochs, more trees
    small_datasets = ['breastw', 'wbc', 'hepatitis', 'lymphography',
                      'cardiotocography', 'wpbc', 'glass', 'wdbc', 'pima']

    # Large datasets: fewer epochs, fewer trees
    large_datasets = ['census', 'covertype', 'donors', 'http', 'fraud',
                     'skin', 'celeba', 'smtp', 'aloi', 'shuttle']

    # High-dimensional datasets: adjust max_depth
    high_dim_datasets = ['mnist', 'speech', 'backdoor', 'census']

    if any(ds in dataset_name for ds in small_datasets):
        params['epochs'] = 100
        params['n_estimators'] = 800
        params['learning_rate'] = 0.05
        params['max_depth'] = 4
    elif any(ds in dataset_name for ds in large_datasets):
        params['epochs'] = 50
        params['n_estimators'] = 400
        params['learning_rate'] = 0.1
        params['max_depth'] = 6
    elif any(ds in dataset_name for ds in high_dim_datasets):
        params['epochs'] = 100
        params['n_estimators'] = 400
        params['learning_rate'] = 0.1
        params['max_depth'] = 8

    return params
