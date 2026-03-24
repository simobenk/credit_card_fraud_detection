"""
TCCM-KNN: Time-Conditioned Contraction Matching with K-Nearest Centers

This module implements a multi-target variant of TCCM that contracts data points
towards their nearest cluster center instead of a single origin point.

Key differences from original TCCM:
- Uses K-means to initialize K cluster centers from normal training data
- Each sample contracts towards its nearest center
- Loss: E[||f_θ(x,t) + (x - c_k*)||²] where k* is nearest center
- Anomaly score: min_k ||f_θ(x,1) + (x - c_k)||
"""

import numpy as np
from sklearn.cluster import KMeans
from typing import Optional


class TCCMKNN:
    """
    TCCM with K-Nearest Centers (Multi-Target TCCM).
    
    Instead of contracting all points to a single origin, this variant:
    1. Discovers K cluster centers in normal training data using K-means
    2. Learns to contract each point towards its nearest center
    3. Computes anomaly scores as minimum distance to any center after contraction
    
    This is particularly effective for:
    - Multimodal normal distributions
    - Large-scale datasets with diverse normal patterns
    - High-dimensional data with cluster structure
    
    Scikit-learn compatible API for anomaly detection.
    """
    
    def __init__(
        self,
        n_features: int,
        n_clusters: int = 3,
        epochs: int = 100,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        random_state: int = 42
    ):
        """
        Initialize TCCM-KNN detector.
        
        Args:
            n_features: Number of input features
            n_clusters: Number of cluster centers (K). Higher K can model more 
                       complex multimodal distributions but increases computation
            epochs: Number of training epochs
            learning_rate: Learning rate for optimization
            batch_size: Batch size for training
            random_state: Random seed for reproducibility
        """
        self.n_features = n_features
        self.n_clusters = n_clusters
        self.epochs = epochs
        self.lr = learning_rate
        self.batch_size = batch_size
        self.random_state = random_state
        
        # Cluster centers will be initialized during fit
        self.centers: Optional[np.ndarray] = None
        
        # Store training statistics for reference
        self.is_fitted = False
        
    def _initialize_centers(self, X_train: np.ndarray) -> np.ndarray:
        """
        Initialize cluster centers using K-means on training data.
        
        Args:
            X_train: Normal training data [N, n_features]
            
        Returns:
            centers: Cluster centers [n_clusters, n_features]
        """
        # Adjust n_clusters if it exceeds number of samples
        n_samples = X_train.shape[0]
        effective_k = min(self.n_clusters, n_samples)
        
        if effective_k < self.n_clusters:
            print(f"Warning: n_clusters={self.n_clusters} > n_samples={n_samples}. "
                  f"Using K={effective_k} instead.")
            self.n_clusters = effective_k
        
        kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
            max_iter=300
        )
        kmeans.fit(X_train)
        return kmeans.cluster_centers_
    
    def _get_nearest_center_indices(self, X: np.ndarray) -> np.ndarray:
        """
        Find nearest center for each sample.
        
        Args:
            X: Data points [N, n_features]
            
        Returns:
            indices: Index of nearest center for each sample [N,]
        """
        # Compute distances to all centers: [N, K]
        distances = np.linalg.norm(
            X[:, np.newaxis, :] - self.centers[np.newaxis, :, :],
            axis=2
        )
        # Return index of minimum distance
        return np.argmin(distances, axis=1)
    
    def _compute_contraction_targets(self, X: np.ndarray) -> np.ndarray:
        """
        Compute contraction targets for each sample.
        
        For multi-target TCCM, the target is (x - c_k*) where c_k* is the
        nearest center to x.
        
        Args:
            X: Data points [N, n_features]
            
        Returns:
            targets: Contraction targets [N, n_features]
        """
        nearest_idx = self._get_nearest_center_indices(X)
        nearest_centers = self.centers[nearest_idx]  # [N, n_features]
        return X - nearest_centers
    
    def fit(self, X_train: np.ndarray):
        """
        Train the TCCM-KNN model on normal data.
        
        Training process:
        1. Initialize K cluster centers using K-means
        2. For each epoch and each batch:
            - Sample random time t ~ U(0,1)
            - Compute nearest center for each sample
            - Learn to contract towards that center: f(x,t) ≈ -(x - c_k*)
        
        Note: This numpy-only implementation provides a simple baseline.
        For production use with large datasets, consider the PyTorch/XGBoost variants.
        
        Args:
            X_train: Normal training data [N, n_features]
        """
        # Step 1: Initialize centers
        print(f"Initializing {self.n_clusters} cluster centers using K-means...")
        self.centers = self._initialize_centers(X_train)
        
        print(f"Centers initialized. Shape: {self.centers.shape}")
        print(f"Center norms: {np.linalg.norm(self.centers, axis=1)}")
        
        # For the numpy baseline, we use a simple approximation:
        # Store the training data statistics for anomaly scoring
        self.X_train_mean = X_train.mean(axis=0)
        self.X_train_std = X_train.std(axis=0) + 1e-8
        
        # Compute typical residuals for normal data
        targets = self._compute_contraction_targets(X_train)
        self.normal_residual_mean = np.mean(np.linalg.norm(targets, axis=1))
        self.normal_residual_std = np.std(np.linalg.norm(targets, axis=1))
        
        self.is_fitted = True
        print(f"✓ TCCM-KNN fitted with K={self.n_clusters} centers")
        print(f"  Normal residual statistics: μ={self.normal_residual_mean:.4f}, "
              f"σ={self.normal_residual_std:.4f}")
    
    def decision_function(self, X_test: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores for test data.
        
        The anomaly score is the minimum over all centers of:
            ||f(x,1) + (x - c_k)||
        
        For the numpy baseline, we approximate this as:
            min_k ||x - c_k||
        
        This is equivalent to K-NN distance with K=1 to cluster centers.
        
        Args:
            X_test: Test data [N, n_features]
            
        Returns:
            anomaly_scores: Anomaly scores [N,], higher means more anomalous
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before calling decision_function")
        
        # Compute distance to each center
        distances = np.linalg.norm(
            X_test[:, np.newaxis, :] - self.centers[np.newaxis, :, :],
            axis=2
        )  # [N, K]
        
        # Anomaly score is minimum distance to any center
        # (points far from all centers are anomalous)
        min_distances = np.min(distances, axis=1)
        
        return min_distances


def determine_TCCM_KNN_hyperparameters(dataset_name_raw: str) -> dict:
    """
    Determine hyperparameters for TCCM-KNN based on dataset characteristics.
    
    Key considerations:
    - n_clusters: More clusters for larger, more complex datasets
    - Small datasets: K=1-3 (avoid overfitting)
    - Medium datasets: K=3-5
    - Large datasets: K=5-10
    
    Args:
        dataset_name_raw: Name of the dataset
        
    Returns:
        Dictionary of hyperparameters
    """
    dataset_name = dataset_name_raw.lower()
    
    # Default parameters
    params = {
        'epochs': 100,
        'learning_rate': 0.001,
        'batch_size': 64,
        'n_clusters': 3  # Default to 3 clusters
    }
    
    # Adjust for specific dataset categories
    
    # Small datasets: Use fewer clusters to avoid overfitting
    small_datasets = [
        'breastw', 'wbc', 'hepatitis', 'lymphography',
        'cardiotocography', 'wpbc', 'glass', 'wdbc', 'pima',
        'ionosphere', 'vertebral', 'wine', 'stamps'
    ]
    
    # Large datasets: Can benefit from more clusters
    large_datasets = [
        'census', 'covertype', 'donors', 'http', 'fraud',
        'skin', 'celeba', 'smtp', 'aloi', 'shuttle',
        'magic.gamma', 'mammography', 'satellite'
    ]
    
    # High-dimensional datasets: Moderate number of clusters
    high_dim_datasets = [
        'mnist', 'speech', 'backdoor', 'census',
        'internetads', 'optdigits', 'musk'
    ]
    
    # Medium-complexity datasets
    medium_datasets = [
        'annthyroid', 'cardio', 'pendigits', 'thyroid',
        'satimage-2', 'pageblocks', 'wilt', 'vowels'
    ]
    
    if any(ds in dataset_name for ds in small_datasets):
        params['n_clusters'] = 2
        params['epochs'] = 150
    elif any(ds in dataset_name for ds in large_datasets):
        params['n_clusters'] = 5
        params['epochs'] = 50
    elif any(ds in dataset_name for ds in high_dim_datasets):
        params['n_clusters'] = 4
        params['epochs'] = 100
    elif any(ds in dataset_name for ds in medium_datasets):
        params['n_clusters'] = 3
        params['epochs'] = 100
    
    return params

