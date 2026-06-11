"""
ML Pipeline
───────────
1. Load & engineer features
2. K-Means demand clustering  (k=4: Low / Medium / High / Peak)
3. Decision Tree pricing rules
4. Save models + enriched dataset
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.features import engineer_features

# ── Paths ────────────────────────────────────────────────────────────────────
BASE   = os.path.dirname(os.path.dirname(__file__))
DATA   = os.path.join(BASE, "data", "hotel_data.csv")
MODELS = os.path.join(BASE, "models")
os.makedirs(MODELS, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load & engineer
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv(DATA)
    df = engineer_features(df)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — K-Means Demand Clustering
# ─────────────────────────────────────────────────────────────────────────────
CLUSTER_FEATURES = [
    "occupancy_rate",
    "demand_score",
    "event_impact_score",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_holiday",
    "is_event",
]

CLUSTER_NAMES = {0: "Low", 1: "Medium", 2: "High", 3: "Peak"}


def train_kmeans(df):
    X = df[CLUSTER_FEATURES].fillna(0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    km = KMeans(n_clusters=4, random_state=42, n_init=15, max_iter=500)
    labels = km.fit_predict(Xs)

    # Map cluster ids to business names by mean occupancy (ascending)
    cluster_occ = (
        pd.Series(labels)
        .groupby(labels)
        .apply(lambda idx: df["occupancy_rate"].iloc[idx.index].mean())
        .sort_values()
    )
    id_to_name = {int(cid): name for cid, name in zip(cluster_occ.index, ["Low", "Medium", "High", "Peak"])}

    df["demand_cluster_id"] = labels
    df["demand_cluster"]    = df["demand_cluster_id"].map(id_to_name)

    print("\n── K-Means cluster summary ──")
    summary = df.groupby("demand_cluster")[["occupancy_rate", "adr", "revpar"]].mean().round(2)
    print(summary)

    # Silhouette score
    from sklearn.metrics import silhouette_score
    sil = silhouette_score(Xs, labels, sample_size=5000, random_state=42)
    print(f"\nSilhouette score: {sil:.4f}  (>0.40 is good)")

    pickle.dump(km,     open(os.path.join(MODELS, "kmeans.pkl"), "wb"))
    pickle.dump(scaler, open(os.path.join(MODELS, "scaler.pkl"), "wb"))
    pickle.dump(id_to_name, open(os.path.join(MODELS, "cluster_map.pkl"), "wb"))

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Decision Tree Pricing Engine
# ─────────────────────────────────────────────────────────────────────────────
PRICING_FEATURES = [
    "occupancy_rate",
    "demand_score",
    "event_impact_score",
    "competitor_gap_ratio",
    "revenue_index",
    "booking_momentum",
    "lead_time_days",
    "cancellation_rate",
    "is_weekend",
    "is_holiday",
    "is_event",
    "month_sin",
    "month_cos",
    # Cluster as numeric (ordinal Low=0..Peak=3)
    "demand_cluster_id",
]

CLUSTER_ORD = {"Low": 0, "Medium": 1, "High": 2, "Peak": 3}


def train_pricing_tree(df):
    df = df.copy()
    df["demand_cluster_id"] = df["demand_cluster"].map(CLUSTER_ORD).fillna(0).astype(int)

    # Target: optimal price = ADR adjusted for competitor gap and RevPAR index
    df["optimal_price"] = (
        df["adr"]
        * (1 + df["competitor_gap_ratio"].clip(-0.15, 0.20) * 0.5)
        * df["revenue_index"].clip(0.80, 1.25)
    ).round(2)

    # Enforce floor/ceiling
    df["optimal_price"] = df[["optimal_price", "price_floor"]].max(axis=1)
    df["optimal_price"] = df[["optimal_price", "price_ceiling"]].min(axis=1)

    X = df[PRICING_FEATURES].fillna(0)
    y = df["optimal_price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    tree = DecisionTreeRegressor(
        max_depth=6,
        min_samples_split=50,
        min_samples_leaf=25,
        random_state=42,
    )
    tree.fit(X_train, y_train)

    y_pred = tree.predict(X_test)
    mae    = mean_absolute_error(y_test, y_pred)
    r2     = r2_score(y_test, y_pred)

    print(f"\n── Decision Tree results ──")
    print(f"MAE : ₹{mae:,.0f}")
    print(f"R²  : {r2:.4f}")
    print(f"\nTop rules (depth ≤ 3):\n")
    print(export_text(tree, feature_names=PRICING_FEATURES, max_depth=3))

    df["recommended_price"] = tree.predict(X).round(2)
    df["revenue_gain"]      = ((df["recommended_price"] - df["adr"]) * df["rooms_sold"]).round(2)

    pickle.dump(tree, open(os.path.join(MODELS, "pricing_tree.pkl"), "wb"))

    return df, {"mae": round(mae, 2), "r2": round(r2, 4)}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline():
    print("Loading data...")
    df = load_data()
    print(f"Rows: {len(df):,}  |  Cols: {df.shape[1]}")

    print("\nTraining K-Means...")
    df = train_kmeans(df)

    print("\nTraining Decision Tree...")
    df, metrics = train_pricing_tree(df)

    out = os.path.join(BASE, "data", "hotel_data_enriched.csv")
    df.to_csv(out, index=False)
    print(f"\nEnriched dataset saved → {out}")
    print(f"Final shape: {df.shape}")
    return df, metrics


if __name__ == "__main__":
    run_pipeline()
