"""Local SHAP explanations for individual accounts.

Two entry points:
  get_local_shap_explanation  — structured SHAP values for the LLM agent
  generate_shap_waterfall_plot — waterfall PNG for the human investigator
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from pathlib import Path


def get_local_shap_explanation(
    X_acct: pd.DataFrame,
    components,
    transaction_idx: int = None,
    top_n: int = 10,
) -> dict:
    """Compute structured SHAP explanation for an account's transaction.

    Parameters
    ----------
    X_acct : pd.DataFrame
        Feature matrix for the account (from get_account_data).
    components : ModelComponents
        Loaded model artifacts.
    transaction_idx : int, optional
        Row index of the transaction to explain.
        Defaults to the highest-scored transaction.
    top_n : int
        Number of top features to return in each direction.

    Returns
    -------
    dict with base_value, transaction_idx, top_risk_drivers,
    top_mitigating_drivers, and internal _shap_values for plot reuse.
    """
    shap_values = components.explainer(X_acct)

    if transaction_idx is None:
        scores = components.model.predict_proba(X_acct)[:, 1]
        transaction_idx = int(np.argmax(scores))

    sv = shap_values[transaction_idx]
    feature_names = components.feature_names

    contributions = []
    for i, feat_name in enumerate(feature_names):
        contributions.append({
            "feature": feat_name,
            "feature_value": round(float(sv.data[i]), 6),
            "shap_value": round(float(sv.values[i]), 6),
            "direction": (
                "increased_risk" if sv.values[i] > 0 else "decreased_risk"
            ),
        })

    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    risk_drivers = [
        c for c in contributions if c["direction"] == "increased_risk"
    ][:top_n]
    mitigating = [
        c for c in contributions if c["direction"] == "decreased_risk"
    ][:top_n]

    return {
        "base_value": round(float(sv.base_values), 6),
        "transaction_idx": transaction_idx,
        "top_risk_drivers": risk_drivers,
        "top_mitigating_drivers": mitigating,
        "_shap_values": shap_values,
    }


def generate_shap_waterfall_plot(
    X_acct: pd.DataFrame,
    components,
    account_id: str,
    transaction_idx: int = None,
    output_dir=None,
    shap_values=None,
) -> str:
    """Create a SHAP waterfall plot and save to disk.

    Parameters
    ----------
    X_acct : pd.DataFrame
        Feature matrix for the account.
    components : ModelComponents
        Loaded model artifacts.
    account_id : str
        Account identifier (used in filename and title).
    transaction_idx : int, optional
        Transaction to plot. Defaults to highest-scored.
    output_dir : str or Path, optional
        Directory to save the plot. Defaults to artifacts/shap/.
    shap_values : shap.Explanation, optional
        Pre-computed SHAP values (from get_local_shap_explanation).
        Avoids recomputing if already available.

    Returns
    -------
    str : Path to the saved waterfall plot.
    """
    if shap_values is None:
        shap_values = components.explainer(X_acct)

    if transaction_idx is None:
        scores = components.model.predict_proba(X_acct)[:, 1]
        transaction_idx = int(np.argmax(scores))

    score = float(
        components.model.predict_proba(X_acct.iloc[[transaction_idx]])[:, 1][0]
    )

    if output_dir is None:
        base_dir = Path(__file__).resolve().parents[2]
        output_dir = base_dir / "artifacts" / "shap"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{account_id}_waterfall.png"

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.waterfall(
        shap_values[transaction_idx], max_display=15, show=False,
    )
    plt.title(
        f"Account {account_id}  (score={score:.4f})",
        fontsize=12, pad=15,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return str(output_path)
