"""LLM-facing tool that combines inference and SHAP explanation.

The Investigation Agent calls get_model_analysis(account_id) and
receives both the risk score and structured SHAP explanation in
one response.  The waterfall plot is saved to disk for the human
investigator; the LLM works with the structured SHAP values.
"""

import json
import logging

from langchain_core.tools import tool

from src.observability import traceable
from src.models.loader import get_model_components
from src.models.inference import get_account_data, score_account
from src.models.explainability import (
    get_local_shap_explanation,
    generate_shap_waterfall_plot,
)

logger = logging.getLogger(__name__)


@traceable(run_type="tool", name="build_model_analysis")
def _build_model_analysis(
    account_id: str,
    include_plot: bool = False,
    top_n: int = 10,
) -> dict:
    """Internal implementation shared by the LangChain tool and direct callers.

    Loads account features once and passes the same data to both
    scoring and SHAP so there is no inconsistency.

    Parameters
    ----------
    account_id : str
        The From_Account identifier to analyze.
    include_plot : bool
        If True, generate and save a SHAP waterfall plot.
    top_n : int
        Number of top features per direction in the SHAP explanation.

    Returns
    -------
    dict
        Flat dictionary with risk score, SHAP drivers, and optional plot path.

    Raises
    ------
    ValueError
        If the account is not found in the dataset.
    """
    components = get_model_components()

    # Load features ONCE — shared by scoring and explanation
    X_acct, meta_acct = get_account_data(account_id, components)

    # --- scoring ---
    score_result = score_account(
        account_id, components, X_acct=X_acct, meta_acct=meta_acct,
    )
    top_idx = score_result["top_transaction_idx"]

    # --- SHAP explanation ---
    explanation = get_local_shap_explanation(
        X_acct, components, transaction_idx=top_idx, top_n=top_n,
    )

    # --- optional waterfall plot (for the human investigator) ---
    plot_path = None
    if include_plot:
        shap_vals = explanation.pop("_shap_values")
        plot_path = generate_shap_waterfall_plot(
            X_acct, components, account_id,
            transaction_idx=top_idx,
            shap_values=shap_vals,
        )
    else:
        explanation.pop("_shap_values", None)

    return {
        "account_id": account_id,
        "risk_score": score_result["risk_score"],
        "mean_score": score_result["mean_score"],
        "predicted_class": score_result["predicted_class"],
        "decision_threshold": score_result["decision_threshold"],
        "risk_level": score_result["risk_level"],
        "n_transactions": score_result["n_transactions"],
        "model_version": score_result["model_version"],
        "score_source": score_result["score_source"],
        "base_value": explanation["base_value"],
        "top_risk_increasing_drivers": explanation["top_risk_drivers"],
        "top_risk_decreasing_drivers": explanation["top_mitigating_drivers"],
        "waterfall_plot_path": plot_path,
    }


@tool
def get_model_analysis(
    account_id: str,
    include_plot: bool = False,
    top_n: int = 10,
) -> str:
    """Retrieve the ML risk score and SHAP explanation for a single account.

    Call this tool to get the fraud-detection model's assessment of an account.
    The result includes the predicted risk score, the decision threshold,
    the risk classification, and the top SHAP feature attributions that
    explain which features increased or decreased the model's score.

    SHAP values are model attributions — they show what the model relied on,
    not causal proof of fraud.

    Args:
        account_id: The From_Account identifier to analyze.
        include_plot: If True, save a SHAP waterfall plot to disk and return the path.
        top_n: Number of top features per direction in the SHAP explanation.

    Returns:
        JSON string with risk score, SHAP drivers, and optional plot path.
    """
    try:
        result = _build_model_analysis(account_id, include_plot, top_n)
        return json.dumps(result, default=str)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    except Exception as exc:
        logger.exception("Model analysis failed for account %s", account_id)
        return json.dumps({"error": f"Model analysis failed: {exc}"})
