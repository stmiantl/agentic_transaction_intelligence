"""Account-level fraud scoring using the trained model.

Looks up pre-computed scores in predictions first.
Falls back to running the model on features if needed.
"""

import numpy as np
import pandas as pd


def get_account_data(account_id: str, components) -> tuple:
    """Load the feature matrix and metadata for one account.

    Both inference and explainability should call this once and
    share the returned objects so they operate on identical data.

    Parameters
    ----------
    account_id : str
        The From_Account identifier.
    components : ModelComponents
        From loader.get_model_components().

    Returns
    -------
    X_acct : pd.DataFrame
        Feature matrix (n_transactions x 45 features), float32.
    meta_acct : pd.DataFrame
        Transaction metadata including pre-computed scores.

    Raises
    ------
    ValueError
        If the account is not found in the dataset.
    """
    preds = components.predictions
    features = components.features
    feature_names = components.feature_names

    mask = preds["From_Account"] == account_id

    if not mask.any():
        raise ValueError(
            f"Account '{account_id}' not found in dataset. "
            f"Use predictions['From_Account'].unique() to list available accounts."
        )

    X_acct = (
        features.loc[mask.values, feature_names]
        .reset_index(drop=True)
        .astype("float32")
    )
    meta_acct = preds.loc[mask].reset_index(drop=True)

    return X_acct, meta_acct


def score_account(account_id: str, components,
                  X_acct=None, meta_acct=None) -> dict:
    """Return the risk assessment for an account.

    Checks pre-computed scores in test_predictions first.
    If the account has features but no pre-computed scores,
    runs model.predict_proba() to generate them.

    Parameters
    ----------
    account_id : str
        The From_Account identifier.
    components : ModelComponents
        From loader.get_model_components().
    X_acct : pd.DataFrame, optional
        Pre-loaded features (avoids redundant loading when the tool
        also needs features for SHAP).
    meta_acct : pd.DataFrame, optional
        Pre-loaded metadata with scores.

    Returns
    -------
    dict
        Structured risk result with keys: account_id, risk_score,
        mean_score, predicted_class, decision_threshold, risk_level,
        n_transactions, model_version, score_source, top_transaction_idx.
    """
    if X_acct is None or meta_acct is None:
        X_acct, meta_acct = get_account_data(account_id, components)

    # Pre-computed scores available?
    if "score" in meta_acct.columns and meta_acct["score"].notna().any():
        scores = meta_acct["score"].values
        score_source = "pre_computed"
    else:
        scores = components.model.predict_proba(X_acct)[:, 1]
        score_source = "model_scored"

    risk_score = float(np.max(scores))
    mean_score = float(np.mean(scores))
    threshold = components.threshold

    predicted_class = 1 if risk_score >= threshold else 0

    if risk_score >= threshold:
        risk_level = "high"
    elif risk_score >= threshold * 0.5:
        risk_level = "medium"
    else:
        risk_level = "low"

    top_txn_idx = int(np.argmax(scores))

    meta = components.metadata
    return {
        "account_id": account_id,
        "risk_score": round(risk_score, 6),
        "mean_score": round(mean_score, 6),
        "predicted_class": predicted_class,
        "decision_threshold": round(threshold, 6),
        "risk_level": risk_level,
        "n_transactions": len(X_acct),
        "model_version": meta.get("model_name", "unknown"),
        "score_source": score_source,
        "top_transaction_idx": top_txn_idx,
        "test_vol95_pct": meta.get("test_vol95_pct"),
        "n_test_rows": meta.get("n_test_rows"),
    }
