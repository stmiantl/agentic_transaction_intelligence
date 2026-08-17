"""Loads and caches reusable model artifacts.

Loads once when first called, then returns the cached components
on subsequent calls. Used by inference.py and explainability.py.

On first run, generates predictions for training-set accounts and
saves ``all_predictions.parquet`` so every account in the dataset
is scoreable.  Subsequent starts load the pre-built file directly.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)


@dataclass
class ModelComponents:
    """Container for all loaded model artifacts."""
    model: object
    feature_names: list
    metadata: dict
    explainer: object
    threshold: float
    predictions: pd.DataFrame
    features: pd.DataFrame


_components: ModelComponents = None


def _build_all_predictions(
    model, feature_names, model_dir, processed_dir,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return combined (train+test) predictions and features.

    If ``all_predictions.parquet`` already exists in *model_dir* it is
    loaded directly.  Otherwise train-set accounts are scored with the
    model and the result is saved for future starts.
    """
    all_preds_path = model_dir / "all_predictions.parquet"
    test_features = pd.read_parquet(processed_dir / "test_features.parquet")
    train_features = pd.read_parquet(processed_dir / "train_features.parquet")

    if all_preds_path.exists():
        all_predictions = pd.read_parquet(all_preds_path)
    else:
        logger.info("Generating predictions for all accounts (one-time)...")

        # --- test predictions (already saved by notebook 3) ---
        test_predictions = pd.read_parquet(model_dir / "test_predictions.parquet")
        test_predictions["split"] = "test"

        # --- score train features ---
        X_train = train_features[feature_names].astype("float32")
        train_scores = model.predict_proba(X_train)[:, 1]

        train_predictions = pd.DataFrame({
            "From_Account": train_features["From_Account"].values,
            "To_Account": train_features["To_Account"].values,
            "Timestamp": train_features["Timestamp"].values,
            "Payment_Format": train_features["Payment_Format"].values,
            "sar_label": train_features["sar_label"].values,
            "score": train_scores,
        })
        train_predictions["rank"] = (
            train_predictions["score"]
            .rank(ascending=False, method="first")
            .astype(int)
        )
        train_predictions["split"] = "train"

        # --- combine and save ---
        all_predictions = pd.concat(
            [test_predictions, train_predictions], ignore_index=True,
        )
        all_predictions.to_parquet(all_preds_path, index=False)
        logger.info(
            "Saved all_predictions.parquet: %d rows "
            "(%d test + %d train)",
            len(all_predictions),
            len(test_predictions),
            len(train_predictions),
        )

    # --- combine features (always in memory, needed for SHAP) ---
    all_features = pd.concat(
        [test_features, train_features], ignore_index=True,
    )

    return all_predictions, all_features


def get_model_components(base_dir=None) -> ModelComponents:
    """Load model artifacts once and cache for subsequent calls.

    Parameters
    ----------
    base_dir : str or Path, optional
        Project root directory. Auto-detected if not provided.

    Returns
    -------
    ModelComponents
    """
    global _components
    if _components is not None:
        return _components

    if base_dir is None:
        base_dir = Path(__file__).resolve().parents[2]
    base_dir = Path(base_dir)

    model_dir = base_dir / "models"
    processed_dir = base_dir / "data" / "processed"

    # --- metadata ---
    with open(model_dir / "model_metadata.json") as f:
        metadata = json.load(f)

    # --- trained classifier ---
    model_name = metadata["model_name"]
    model = joblib.load(model_dir / f"{model_name}_fraud_model.joblib")

    # --- feature-name list ---
    with open(model_dir / "model_feature_list.json") as f:
        feature_names = json.load(f)

    # --- SHAP explainer (built once, reused for every account) ---
    explainer = shap.TreeExplainer(model)

    # --- all predictions + features (train + test) ---
    all_predictions, all_features = _build_all_predictions(
        model, feature_names, model_dir, processed_dir,
    )

    # --- decision threshold at 95 % recall on the TEST set only ---
    test_preds = all_predictions.loc[all_predictions["split"] == "test"]
    sorted_preds = (
        test_preds
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )
    total_positive = sorted_preds["sar_label"].sum()
    cum_recall = sorted_preds["sar_label"].cumsum() / total_positive
    row_95 = (cum_recall >= 0.95).idxmax()
    threshold = float(sorted_preds.loc[row_95, "score"])

    _components = ModelComponents(
        model=model,
        feature_names=feature_names,
        metadata=metadata,
        explainer=explainer,
        threshold=threshold,
        predictions=all_predictions,
        features=all_features,
    )

    return _components
