"""
run_multitarget.py
==================
Runs MultiTargetTCCM (BIC, Silhouette, Elbow) and TCCM baseline
on all .parquet files found in a given directory.

Results are saved as .npz files in ./results_all/ using the same
format as Full_experiments.py, so AggregateResults.py can read them
directly without any modification.

Usage (from the root of the TCCM project):
    python run_multitarget.py --data_dir /path/to/parquet/folder

Optional arguments:
    --results_dir   Where to save .npz results   (default: ./results_all)
    --random_seed   Reproducibility seed          (default: 0)
    --test_size     Fraction used for test        (default: 0.3)
    --K_max         Max K to search over          (default: 10)
    --sample_k      Max normal rows for K search  (default: 50000)
    --time_limit    Per-model time limit (seconds) (default: 86400)

Example:
    python run_multitarget.py \
        --data_dir /gpfs/workdir/benkiranmo/tccm-xgboost/fraud_data_2021_2022 \
        --results_dir ./results_all \
        --random_seed 0
"""

import os
import time
import argparse
import warnings
warnings.filterwarnings("ignore")
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

from utils import set_seed
from FMAD.FlowMatchingAD import TCCM
from FMAD.MultiTargetAD import MultiTargetTCCM
from FMAD.functions import determine_FMAD_hyperparameters

# ==========================
# Columns to drop — identifiers, not features
# ==========================
COLS_TO_DROP = ['card', 'datetime', 'localdatetime', 'id', 'merchant']
LABEL_COL = 'fraud'


# ==========================
# Data Loading
# ==========================

def load_parquet_dataset(parquet_path, test_size=0.3, random_state=0):
    """
    Load a .parquet file and return train/test splits.

    - Drops identifier columns (not features)
    - Drops the label column from X
    - Handles NaN and inf values produced by nbstd features (see features-doc)
    - Splits normal samples 70/30 for train/test
    - All anomalies go to test only (same convention as ADBench / load_adbench_npz)

    Returns:
        X_train : np.ndarray (n_train, n_features) — normal samples only
        y_train : np.ndarray (n_train,)            — all zeros
        X_test  : np.ndarray (n_test, n_features)  — normal + anomaly
        y_test  : np.ndarray (n_test,)             — 0/1
    """
    print(f"  📂 Loading {os.path.basename(parquet_path)}...")
    df = pd.read_parquet(parquet_path)

    # Drop identifier columns that exist in this file
    cols_to_drop = [c for c in COLS_TO_DROP if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Separate label
    y = df[LABEL_COL].values.astype(int)
    X = df.drop(columns=[LABEL_COL])

    # Keep only numeric columns
    X = X.select_dtypes(include=[np.number])

    # Replace NaN and inf — produced by nbstd features when std=0 (see features-doc)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(-1)  # convention from features-doc: nbstd NaN/inf → -1

    X = X.values.astype(np.float32)

    print(f"     Shape: {X.shape}")
    print(f"     Normal: {np.sum(y==0):,}  Fraud: {np.sum(y==1):,} "
          f"({100*np.mean(y==1):.3f}%)")

    # Split: normal samples → train/test, all anomalies → test only
    X_normal = X[y == 0]
    X_anomaly = X[y == 1]

    X_normal_train, X_normal_test = train_test_split(
        X_normal, test_size=test_size, random_state=random_state, shuffle=True
    )

    X_test = np.vstack([X_normal_test, X_anomaly])
    y_test = np.concatenate([
        np.zeros(len(X_normal_test), dtype=int),
        np.ones(len(X_anomaly), dtype=int)
    ])

    y_train = np.zeros(len(X_normal_train), dtype=int)

    # Normalize — fit on train only, transform test (no data leakage)
    scaler = StandardScaler()
    X_normal_train = scaler.fit_transform(X_normal_train)
    X_test = scaler.transform(X_test)

    print(f"     Train (normal): {len(X_normal_train):,} | "
          f"Test (normal+fraud): {len(X_test):,}")

    return X_normal_train, y_train, X_test, y_test


def _prepare_features(df):
    """Drop identifier columns, keep numeric features, fill NaN/inf."""
    cols_to_drop = [c for c in COLS_TO_DROP if c in df.columns]
    X = df.drop(columns=cols_to_drop + [LABEL_COL], errors='ignore')
    X = X.select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(-1)
    return X.values.astype(np.float32)


def load_all_parquet(data_dir, test_size=0.3, random_state=0, single_file=None, max_rows=None):
    """
    Load .parquet files with a CHRONOLOGICAL 70/30 split,
    processing files ONE BY ONE to avoid OOM.

    Memory strategy:
        164 GB on disk cannot fit in RAM all at once.
        Files are numbered _0 to _11 and assumed chronologically ordered
        (same author, same creation date — verified by ls -lh).
        First 70% of files  → train (files _0 to _7)
        Last  30% of files  → test  (files _8 to _11)

        Each file is loaded, processed, and released from RAM before
        loading the next one. Only float32 numpy arrays are kept.

    Normalization:
        StandardScaler is fit incrementally on train files using
        partial_fit(), then applied to test files.
        This avoids any leakage from test → train.

    Returns:
        X_train : np.ndarray (n_train, n_features) — normal only
        y_train : np.ndarray (n_train,)            — all zeros
        X_test  : np.ndarray (n_test,  n_features) — normal + fraud
        y_test  : np.ndarray (n_test,)             — 0/1
    """
    from sklearn.preprocessing import StandardScaler
    import gc

    parquet_files = sorted([
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.endswith('.parquet')
    ])

    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in {data_dir}")

    if single_file is not None:
        parquet_files = [os.path.join(data_dir, single_file)]

    n_files = len(parquet_files)

    # Si un seul fichier : split par lignes, pas par fichiers
    if n_files == 1:
        print(f"\n📦 Single file mode — chronological split by rows")
        pf = pq.ParquetFile(parquet_files[0])
        # Lire seulement le premier batch de max_rows lignes
        rows_to_read = max_rows if max_rows else None
        df = next(pf.iter_batches(batch_size=rows_to_read)).to_pandas()
        cutoff = int(len(df) * (1 - test_size))
        df_train = df.iloc[:cutoff]
        df_test  = df.iloc[cutoff:]
    
        y_train_all = df_train[LABEL_COL].values.astype(int)
        y_test      = df_test[LABEL_COL].values.astype(int)
        X_train_all = _prepare_features(df_train)
        X_test_raw  = _prepare_features(df_test)
        del df, df_train, df_test
        gc.collect()
    
        scaler = StandardScaler()
        mask_normal = (y_train_all == 0)
        X_train = scaler.fit_transform(X_train_all[mask_normal])
        y_train = np.zeros(len(X_train), dtype=int)
        X_test  = scaler.transform(X_test_raw)
        del X_train_all, X_test_raw
        gc.collect()
    
        print(f"   X_train: {X_train.shape} | X_test: {X_test.shape}")
        print(f"   Fraud rate in test: {100*np.mean(y_test):.3f}%")
        return X_train, y_train, X_test, y_test
    
    ####
    n_train_files = int(n_files * (1 - test_size))  # 8 out of 12
    train_files = parquet_files[:n_train_files]
    test_files  = parquet_files[n_train_files:]

    print(f"\n📦 Found {n_files} .parquet files")
    print(f"📊 Chronological split: {len(train_files)} train files "
          f"/ {len(test_files)} test files")
    print(f"   Train: {[os.path.basename(f) for f in train_files]}")
    print(f"   Test : {[os.path.basename(f) for f in test_files]}")

    # ------------------------------------------------------------------
    # Pass 1 — fit StandardScaler on train files (incremental)
    # ------------------------------------------------------------------
    print("\n🔧 Pass 1/2 — Fitting StandardScaler on train files...")
    scaler = StandardScaler()

    for path in train_files:
        print(f"  📂 {os.path.basename(path)} — fitting scaler...")
        df = pd.read_parquet(path)
        if max_rows:
            df = df.iloc[:max_rows]
        mask_normal = (df[LABEL_COL].values.astype(int) == 0)
        X = _prepare_features(df)
        scaler.partial_fit(X[mask_normal])
        del df, X, mask_normal
        gc.collect()

    # ------------------------------------------------------------------
    # Pass 2 — load train files, scale, keep only normals
    # ------------------------------------------------------------------
    print("\n📥 Pass 2/2 — Loading and scaling train files...")
    X_train_list = []
    n_fraud_train = 0

    for path in train_files:
        print(f"  📂 {os.path.basename(path)}...")
        df = pd.read_parquet(path)
        if max_rows:
            df = df.iloc[:max_rows]
        y  = df[LABEL_COL].values.astype(int)
        X  = _prepare_features(df)
        del df
        gc.collect()

        mask_normal = (y == 0)
        n_fraud_train += np.sum(~mask_normal)
        X_normal = scaler.transform(X[mask_normal])
        X_train_list.append(X_normal)
        del X, y, mask_normal, X_normal
        gc.collect()

    X_train = np.vstack(X_train_list)
    y_train = np.zeros(len(X_train), dtype=int)
    del X_train_list
    gc.collect()

    if n_fraud_train > 0:
        print(f"   ⚠️  {n_fraud_train:,} fraud in train period → excluded")

    print(f"   X_train: {X_train.shape}")

    # ------------------------------------------------------------------
    # Load test files
    # ------------------------------------------------------------------
    print("\n📥 Loading and scaling test files...")
    X_test_list = []
    y_test_list = []

    for path in test_files:
        print(f"  📂 {os.path.basename(path)}...")
        df = pd.read_parquet(path)
        if max_rows:
            df = df.iloc[:max_rows]
        y  = df[LABEL_COL].values.astype(int)
        X  = _prepare_features(df)
        del df
        gc.collect()

        X_scaled = scaler.transform(X)
        X_test_list.append(X_scaled)
        y_test_list.append(y)
        del X, X_scaled, y
        gc.collect()

    X_test = np.vstack(X_test_list)
    y_test = np.concatenate(y_test_list)
    del X_test_list, y_test_list
    gc.collect()

    print(f"   X_test : {X_test.shape}")
    print(f"   Fraud rate in test: {100*np.mean(y_test):.3f}%")

    return X_train, y_train, X_test, y_test


# ==========================
# Training & Evaluation
# ==========================

def train_and_evaluate(model, X_train, X_test, y_test, model_name):
    """
    Train a model and compute AUROC / AUPRC.
    Same interface as train_and_eval() in Full_experiments.py.

    Returns:
        auc       : float
        pr        : float
        scores    : np.ndarray (n_test,)
        train_time: float (seconds)
        test_time : float (seconds)
    """
    print(f"\n  🏋️  Training {model_name}...")

    # Train
    t0 = time.time()
    model.fit(X_train)
    train_time = time.time() - t0

    # Score
    t0 = time.time()
    scores = model.decision_function(X_test)
    test_time = time.time() - t0

    # Replace NaN/inf in scores (safety net)
    scores = np.nan_to_num(scores, nan=0.0, posinf=1e10, neginf=-1e10)

    auc = roc_auc_score(y_test, scores)
    pr  = average_precision_score(y_test, scores)

    print(f"     ✅ AUROC: {auc:.4f} | AUPRC: {pr:.4f} "
          f"| Train: {train_time:.1f}s | Score: {test_time:.1f}s")

    if hasattr(model, 'K_'):
        print(f"     🎯 K selected: {model.K_}")

    return auc, pr, scores, train_time, test_time


def save_result(results_dir, dataset_name, model_name, seed,
                auc, pr, scores, y_test, train_time, test_time, elapsed):
    """
    Save results as .npz in the same format as Full_experiments.py.

    File: {results_dir}/{dataset_name}-{model_name}-{seed}.npz
    Keys: result, y_test, scores
    """
    os.makedirs(results_dir, exist_ok=True)

    model_type = "Deep Learning"
    result = [
        model_name,
        model_type,
        auc,
        pr,
        elapsed,
        train_time,
        test_time
    ]

    filepath = os.path.join(results_dir, f"{dataset_name}-{model_name}-{seed}")
    np.savez_compressed(
        filepath + ".npz",
        result=result,
        y_test=y_test,
        scores=scores
    )
    print(f"     💾 Saved → {filepath}.npz")


# ==========================
# Hyperparameters
# ==========================

def get_hyperparams(dataset_name):
    """
    Try to get hyperparameters from determine_FMAD_hyperparameters().
    If the dataset name is not recognized (fraud data is not in ADBench),
    fall back to sensible defaults for large datasets.
    """
    try:
        return determine_FMAD_hyperparameters(dataset_name)
    except Exception:
        # Default for large datasets (100M rows)
        return {
            "epochs": 5,
            "learning_rate": 0.005,
            "batch_size": 1024
        }


# ==========================
# Main
# ==========================

def main(args):
    set_seed(args.random_seed)

    # --- Load all parquet files ---
    X_train, y_train, X_test, y_test = load_all_parquet(
        data_dir=args.data_dir,
        test_size=args.test_size,
        random_state=args.random_seed,
        single_file=args.single_file,
        max_rows=args.max_rows
    )

    n_features = X_train.shape[1]
    dataset_name = os.path.basename(args.data_dir.rstrip('/'))
    seed = args.random_seed

    print(f"\n{'='*70}")
    print(f"  Dataset : {dataset_name}")
    print(f"  Features: {n_features}")
    print(f"  Seed    : {seed}")
    print(f"{'='*70}")

    # Hyperparameters
    hyparam = get_hyperparams(dataset_name)
    epochs   = hyparam["epochs"]
    lr       = hyparam["learning_rate"]
    bs       = hyparam["batch_size"]

    print(f"\n⚙️  Hyperparameters: epochs={epochs}, lr={lr}, batch_size={bs}")
    print(f"   K_max={args.K_max} | k_sample={args.sample_k} rows for K selection")

    # Subsample for K selection (GMM+BIC on 100M rows is infeasible)
    # The actual training still uses all X_train
    n_for_k = min(args.sample_k, len(X_train))
    idx = np.random.choice(len(X_train), n_for_k, replace=False)
    X_for_k_selection = X_train[idx]
    print(f"\n🔍 K selection will use {n_for_k:,} rows (subsample of train)")

    # Models to run
    models_to_run = [
        (
            "TCCM",
            TCCM(n_features=n_features, epochs=epochs,
                 learning_rate=lr, batch_size=bs)
        ),
        (
            "MultiTargetTCCM_BIC",
            MultiTargetTCCM(n_features=n_features, epochs=epochs,
                            learning_rate=lr, batch_size=bs,
                            K_max=args.K_max, k_method="bic",
                            random_state=seed)
        ),
        (
            "MultiTargetTCCM_Silhouette",
            MultiTargetTCCM(n_features=n_features, epochs=epochs,
                            learning_rate=lr, batch_size=bs,
                            K_max=args.K_max, k_method="silhouette",
                            random_state=seed)
        ),
        (
            "MultiTargetTCCM_Elbow",
            MultiTargetTCCM(n_features=n_features, epochs=epochs,
                            learning_rate=lr, batch_size=bs,
                            K_max=args.K_max, k_method="elbow",
                            random_state=seed)
        ),
    ]

    # --- Run each model ---
    summary = []

    for model_name, model in models_to_run:
        print(f"\n{'─'*70}")
        print(f"  Model: {model_name}")
        print(f"{'─'*70}")

        filepath = os.path.join(args.results_dir,
                f"{dataset_name}-{model_name}-{seed}.npz")
        if os.path.exists(filepath):
            print(f"  ⏭️  {model_name} already done, skipping.")
            continue
        # For MultiTarget models: run K selection on subsample,
        # then fit on full X_train
        if isinstance(model, MultiTargetTCCM):
            print(f"  🔍 Selecting K on {n_for_k:,} rows...")
            from FMAD.MultiTargetAD import K_SELECTION_METHODS
            select_fn = K_SELECTION_METHODS[model.k_method]
            K_opt, init_centers = select_fn(
                X_for_k_selection,
                K_max=args.K_max,
                random_state=seed
            )
            model.K_ = K_opt
            print(f"  ✅ K selected: {K_opt}")

            # Inject pre-selected K and centers to skip re-selection in fit()
            from FMAD.MultiTargetAD import MultiTargetFlowMatching
            model.model = MultiTargetFlowMatching(
                input_dim=n_features,
                K=K_opt,
                time_embed_dim=model.time_embed_dim,
                init_centers=init_centers,
            )

            # Train manually (bypass fit's internal K selection)
            from torch.utils.data import DataLoader, TensorDataset
            import torch
            import torch.nn as nn

            X_tensor = torch.tensor(X_train, dtype=torch.float32)
            dummy_y = torch.zeros(len(X_tensor), dtype=torch.long)
            loader = DataLoader(
                TensorDataset(X_tensor, dummy_y),
                batch_size=bs, shuffle=True
            )
            optimizer = torch.optim.Adam(model.model.parameters(), lr=lr)

            print(f"  🏋️  Training on {len(X_train):,} rows...")
            t0 = time.time()
            model.model.train()
            for ep in range(epochs):
                for batch_x, _ in loader:
                    optimizer.zero_grad()
                    t_batch = torch.rand(batch_x.shape[0], 1,
                                        device=batch_x.device)
                    loss = model.model.loss(batch_x, t_batch)
                    loss.backward()
                    optimizer.step()
                print(f"     Epoch {ep+1}/{epochs} done")
            train_time = time.time() - t0

            # Score
            import torch
            t0 = time.time()
            X_t = torch.tensor(X_test, dtype=torch.float32)
            model.model.eval()
            with torch.no_grad():
                scores = model.model.anomaly_score(X_t).cpu().numpy()
            test_time = time.time() - t0

            scores = np.nan_to_num(scores, nan=0.0, posinf=1e10, neginf=-1e10)
            auc = roc_auc_score(y_test, scores)
            pr  = average_precision_score(y_test, scores)
            elapsed = train_time + test_time

            print(f"  ✅ AUROC: {auc:.4f} | AUPRC: {pr:.4f} "
                  f"| Train: {train_time:.1f}s")

        else:
            # TCCM baseline — standard fit/decision_function
            t_start = time.time()
            auc, pr, scores, train_time, test_time = train_and_evaluate(
                model, X_train, X_test, y_test, model_name
            )
            elapsed = time.time() - t_start

        # Save
        save_result(
            results_dir=args.results_dir,
            dataset_name=dataset_name,
            model_name=model_name,
            seed=seed,
            auc=auc, pr=pr,
            scores=scores,
            y_test=y_test,
            train_time=train_time,
            test_time=test_time,
            elapsed=elapsed
        )

        summary.append({
            "model": model_name,
            "AUROC": round(auc, 4),
            "AUPRC": round(pr, 4),
            "train_time_s": round(train_time, 1)
        })

    # --- Final summary ---
    print(f"\n{'='*70}")
    print("  ✅ DONE — Summary")
    print(f"{'='*70}")
    print(f"\n  {'Model':<30} {'AUROC':>8} {'AUPRC':>8} {'Train(s)':>10}")
    print(f"  {'─'*58}")
    for r in summary:
        print(f"  {r['model']:<30} {r['AUROC']:>8.4f} "
              f"{r['AUPRC']:>8.4f} {r['train_time_s']:>10.1f}")

    print(f"\n  Results saved in: {args.results_dir}/")
    print(f"  Run AggregateResults.py to compile all results.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run MultiTargetTCCM on a folder of .parquet datasets"
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Path to folder containing .parquet files"
    )
    parser.add_argument(
        "--results_dir", type=str, default="./results_all",
        help="Where to save .npz result files (default: ./results_all)"
    )
    parser.add_argument(
        "--random_seed", type=int, default=0,
        help="Random seed (default: 0)"
    )
    parser.add_argument(
        "--test_size", type=float, default=0.3,
        help="Fraction of normal data used for test (default: 0.3)"
    )
    parser.add_argument(
        "--K_max", type=int, default=10,
        help="Max number of clusters K to consider (default: 10)"
    )
    parser.add_argument(
        "--sample_k", type=int, default=50000,
        help="Number of rows to subsample for K selection (default: 50000)"
    )
    parser.add_argument(
        "--time_limit", type=int, default=86400,
        help="Time limit per model in seconds (default: 86400 = 24h)"
    )
    parser.add_argument('--single_file', type=str, default=None,
                    help='Nom d un seul fichier parquet à utiliser'
    )
    parser.add_argument('--max_rows', type=int, default=None,
                    help='Nombre max de lignes à lire'
    )

    args = parser.parse_args()
    main(args)
