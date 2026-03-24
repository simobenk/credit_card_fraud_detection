import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

from FMAD.functions import SinusoidalTimeEmbedding


# ==========================
# Multi-Target Flow Matching Network
# ==========================

class MultiTargetFlowMatching(nn.Module):
    """
    Multi-Target TCCM: K learnable contraction centers.

    Extension of FlowMatching (functions.py) where instead of contracting
    toward the origin, each sample contracts toward its nearest center
    among K learnable centers.

    Architecture is identical to FlowMatching (functions.py):
        - SinusoidalTimeEmbedding (imported from functions.py)
        - 2-hidden-layer MLP [256, 256]

    Loss  : E[ min_k || v_θ(x,t) + (x - c_k) ||² ]
    Score : min_k || v_θ(x,1) + (x - c_k) ||₂

    When K=1 and c_0=0, reduces exactly to baseline TCCM.

    Args:
        input_dim     : number of input features
        K             : number of contraction centers
        time_embed_dim: sinusoidal embedding dim (default 128, same as project)
        init_centers  : np.ndarray (K, input_dim) — K-Means initialization
    """
    def __init__(self, input_dim, K=2, time_embed_dim=128, init_centers=None):
        super().__init__()
        self.K = K
        self.input_dim = input_dim

        # Same time embedding as FlowMatching in functions.py
        # SinusoidalTimeEmbedding.forward() does t.view(-1,1) internally,
        # so it accepts both t of shape (B,) and (B,1)
        self.time_embedding = SinusoidalTimeEmbedding(time_embed_dim)

        # Same MLP architecture as FlowMatching in functions.py
        self.model = nn.Sequential(
            nn.Linear(input_dim + time_embed_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, input_dim)
        )

        # K learnable contraction centers
        if init_centers is not None:
            self.centers = nn.Parameter(torch.FloatTensor(init_centers))
        else:
            self.centers = nn.Parameter(torch.randn(K, input_dim) * 0.1)

    def forward(self, x, t):
        """Predict velocity vector v(x, t)."""
        t_emb = self.time_embedding(t)         # (B, time_embed_dim)
        x_t = torch.cat([x, t_emb], dim=1)    # (B, input_dim + time_embed_dim)
        return self.model(x_t)                 # (B, input_dim)

    def loss(self, x, t):
        """
        Multi-target contraction loss (from smallknn_v2.py).

        For each sample, compute squared residual toward every center,
        keep only the minimum (nearest center).

        Loss = mean( min_k || v(x,t) + (x - c_k) ||² )
        """
        v_xt = self.forward(x, t)
        batch_size = x.shape[0]

        x_expanded = x.unsqueeze(1).expand(-1, self.K, -1)
        centers_expanded = self.centers.unsqueeze(0).expand(batch_size, -1, -1)
        v_expanded = v_xt.unsqueeze(1).expand(-1, self.K, -1)

        distances = torch.sum(
            (v_expanded + (x_expanded - centers_expanded)) ** 2, dim=2
        )  # (B, K)

        min_distances, _ = torch.min(distances, dim=1)  # (B,)
        return torch.mean(min_distances)

    def anomaly_score(self, x):
        """
        Anomaly score at t=1 

        S(x) = min_k || v(x,1) + (x - c_k) ||₂

        Consistent with FlowMatchingAD.py: uses t of shape (B, 1)
        since SinusoidalTimeEmbedding handles both shapes via view(-1,1).
        """
        t = torch.ones(x.shape[0], 1, device=x.device)
        v_x1 = self.forward(x, t)
        batch_size = x.shape[0]

        x_expanded = x.unsqueeze(1).expand(-1, self.K, -1)
        centers_expanded = self.centers.unsqueeze(0).expand(batch_size, -1, -1)
        v_expanded = v_x1.unsqueeze(1).expand(-1, self.K, -1)

        distances = torch.norm(
            v_expanded + (x_expanded - centers_expanded), dim=2
        )  # (B, K)
        min_distances, _ = torch.min(distances, dim=1)  # (B,)
        return min_distances


# ==========================
# K Selection Strategies
# ==========================

def select_k_bic(X, K_max=10, random_state=42):
    """
    Select K using GMM + BIC (Bayesian Information Criterion).
    Lower BIC = better model (penalizes complexity).
    From smallknn_v2.py — select_k_with_bic().

    Returns: (K_optimal: int, centers: np.ndarray (K, D))
    """
    bic_scores = []
    for K in range(1, K_max + 1):
        gmm = GaussianMixture(
            n_components=K, covariance_type='full',
            random_state=random_state, n_init=10
        )
        gmm.fit(X)
        bic_scores.append(gmm.bic(X))

    K_opt = int(np.argmin(bic_scores) + 1)
    return K_opt, _kmeans_centers(X, K_opt, random_state)


def select_k_silhouette(X, K_max=10, random_state=42):
    """
    Select K using K-Means + Silhouette Score.
    Higher = better separated clusters. K=1 → 0 (no silhouette).

    Returns: (K_optimal: int, centers: np.ndarray (K, D))
    """
    scores = [0]  # K=1 placeholder
    for K in range(2, K_max + 1):
        km = KMeans(n_clusters=K, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        scores.append(silhouette_score(X, labels))

    K_opt = int(np.argmax(scores) + 1)
    return K_opt, _kmeans_centers(X, K_opt, random_state)


def select_k_elbow(X, K_max=10, random_state=42):
    """
    Select K using K-Means + Elbow Method (inertia).
    Elbow detected via maximum angle between consecutive segments.

    Returns: (K_optimal: int, centers: np.ndarray (K, D))
    """
    inertias = []
    for K in range(1, K_max + 1):
        km = KMeans(n_clusters=K, random_state=random_state, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)

    x_norm = np.array(range(1, K_max + 1)) / K_max
    y_norm = np.array(inertias) - np.min(inertias)
    y_range = np.max(inertias) - np.min(inertias)
    y_norm = y_norm / y_range if y_range > 0 else y_norm

    angles = []
    for i in range(1, len(x_norm) - 1):
        v1 = np.array([x_norm[i] - x_norm[i-1], y_norm[i] - y_norm[i-1]])
        v2 = np.array([x_norm[i+1] - x_norm[i], y_norm[i+1] - y_norm[i]])
        cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
        angles.append(np.arccos(np.clip(cos_a, -1, 1)))

    K_opt = int(np.argmax(angles) + 2) if angles else 2  # +2: angles start at K=2
    K_opt = int(np.clip(K_opt, 1, K_max))
    return K_opt, _kmeans_centers(X, K_opt, random_state)


def _kmeans_centers(X, K, random_state):
    """Fit K-Means, return cluster centers (K, D). Used by all selection methods."""
    km = KMeans(n_clusters=K, random_state=random_state, n_init=10)
    km.fit(X)
    return km.cluster_centers_


K_SELECTION_METHODS = {
    "bic":        select_k_bic,
    "silhouette": select_k_silhouette,
    "elbow":      select_k_elbow,
}


# ==========================
# MultiTargetTCCM — sklearn-like API
# ==========================

class MultiTargetTCCM:
    """
    Multi-Target Time-Conditioned Contraction Matching (MT-TCCM).

    Same sklearn-like API as TCCM in FlowMatchingAD.py:
        model.fit(X_train)
        model.decision_function(X_test)

    Plugs directly into Full_experiments.py with zero pipeline changes.

    Args:
        n_features    : number of input features
        epochs        : training epochs
        learning_rate : Adam lr
        batch_size    : mini-batch size
        K_max         : max K to consider
        k_method      : "bic" | "silhouette" | "elbow"
        random_state  : reproducibility seed
        time_embed_dim: sinusoidal embedding dim (default 128)
    """

    def __init__(
        self,
        n_features,
        epochs=100,
        learning_rate=0.001,
        batch_size=64,
        K_max=10,
        k_method="bic",
        random_state=42,
        time_embed_dim=128,
    ):
        if k_method not in K_SELECTION_METHODS:
            raise ValueError(
                f"k_method must be one of {list(K_SELECTION_METHODS.keys())}, got '{k_method}'"
            )

        self.n_features = n_features
        self.epochs = epochs
        self.lr = learning_rate
        self.batch_size = batch_size
        self.K_max = K_max
        self.k_method = k_method
        self.random_state = random_state
        self.time_embed_dim = time_embed_dim

        self.model = None
        self.K_ = None  # accessible after fit() for inspection

    def fit(self, X_train):
        """
        1. Select K automatically from X_train.
        2. Initialize centers with K-Means.
        3. Train with multi-target contraction loss.

        Follows the same training loop as TCCM.fit() in FlowMatchingAD.py.
        t sampled as (B, 1) — consistent with FlowMatchingAD.py.

        Args:
            X_train: np.ndarray (n_samples, n_features) — normal samples only.
        """
        # Step 1: select K
        select_fn = K_SELECTION_METHODS[self.k_method]
        K_opt, init_centers = select_fn(
            X_train, K_max=self.K_max, random_state=self.random_state
        )
        self.K_ = K_opt

        # Step 2: build model
        self.model = MultiTargetFlowMatching(
            input_dim=self.n_features,
            K=K_opt,
            time_embed_dim=self.time_embed_dim,
            init_centers=init_centers,
        )

        # Step 3: train — same loop structure as FlowMatchingAD.py
        X_tensor = torch.tensor(X_train, dtype=torch.float32)
        dummy_y = torch.zeros(len(X_tensor), dtype=torch.long)
        loader = DataLoader(
            TensorDataset(X_tensor, dummy_y),
            batch_size=self.batch_size,
            shuffle=True,
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        self.model.train()
        for _ in range(self.epochs):
            for batch_x, _ in loader:
                optimizer.zero_grad()
                # t shape: (B, 1) — consistent with FlowMatchingAD.py
                t = torch.rand(batch_x.shape[0], 1, device=batch_x.device)
                loss = self.model.loss(batch_x, t)
                loss.backward()
                optimizer.step()

        return self

    def decision_function(self, X_test):
        """
        Compute anomaly scores.

        Score = min_k || v(x,1) + (x - c_k) ||₂
        Higher = more anomalous.

        Same signature as TCCM.decision_function() in FlowMatchingAD.py.

        Args:
            X_test: np.ndarray (n_samples, n_features)

        Returns:
            anomaly_scores: np.ndarray (n_samples,)
        """
        if self.model is None:
            raise RuntimeError("Model not fitted yet. Call fit() first.")

        X = torch.tensor(X_test, dtype=torch.float32)
        device = next(self.model.parameters()).device
        X = X.to(device)

        self.model.eval()
        with torch.no_grad():
            scores = self.model.anomaly_score(X)

        return scores.cpu().numpy()