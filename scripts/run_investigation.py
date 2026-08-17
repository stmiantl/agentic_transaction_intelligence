"""Run a full investigation workflow for a single account.

Usage:
    python scripts/run_investigation.py --account-id ACCOUNT_ID
    python scripts/run_investigation.py --account-id ACCOUNT_ID --save-json report.json
    python scripts/run_investigation.py --account-id ACCOUNT_ID --max-revisions 1
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv

load_dotenv(project_root / ".env")


def main():
    parser = argparse.ArgumentParser(
        description="Run an AML investigation workflow for a single account."
    )
    parser.add_argument(
        "--account-id",
        required=True,
        help="The From_Account identifier to investigate.",
    )
    parser.add_argument(
        "--max-revisions",
        type=int,
        default=2,
        help="Maximum revision cycles (default: 2).",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Path to save the structured report as JSON.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(name)-30s  %(levelname)-8s  %(message)s",
    )
    logger = logging.getLogger("run_investigation")

    # --- Validate environment ---
    import os

    llm_model = os.environ.get("LLM_MODEL")
    if not llm_model:
        logger.error(
            "LLM_MODEL environment variable is not set. "
            "Set it in .env or your shell, e.g.: "
            "LLM_MODEL=anthropic:claude-sonnet-4-5-20250929"
        )
        sys.exit(1)

    # --- Validate data artifacts exist ---
    from src.models.loader import get_model_components

    try:
        logger.info("Loading model artifacts...")
        get_model_components(base_dir=project_root)
    except FileNotFoundError as exc:
        logger.error("Missing model artifact: %s", exc)
        sys.exit(1)

    # --- Validate account exists ---
    from src.models.inference import get_account_data

    components = get_model_components()
    try:
        get_account_data(args.account_id, components)
    except ValueError as exc:
        logger.error(str(exc))
        sys.exit(1)

    # --- Build and run the workflow ---
    from src.workflow.graph import build_investigation_graph

    logger.info("Building investigation graph (max_revisions=%d)", args.max_revisions)
    graph = build_investigation_graph(max_revisions=args.max_revisions)

    initial_state = {
        "account_id": args.account_id,
        "user_request": f"Investigate account {args.account_id}",
        "revision_count": 0,
        "max_revisions": args.max_revisions,
        "errors": [],
        "status": "starting",
    }

    logger.info("Starting investigation for account %s", args.account_id)
    final_state = graph.invoke(initial_state)

    # --- Display results ---
    status = final_state.get("status", "unknown")
    logger.info("Workflow completed with status: %s", status)

    final_report = final_state.get("final_report")
    if final_report:
        print("\n" + "=" * 70)
        print("INVESTIGATION REPORT")
        print("=" * 70)

        print(f"\nAccount:    {final_report.get('account_id')}")
        print(f"Risk Score: {final_report.get('risk_score')}")
        print(f"Review:     {final_report.get('review_status')}")

        narrative = final_report.get("draft_narrative", "")
        if narrative:
            print(f"\n{'-' * 70}")
            print(narrative)
            print(f"{'-' * 70}")

        warnings = final_report.get("unresolved_issues", [])
        if warnings:
            print("\nUnresolved review issues:")
            for w in warnings:
                print(f"  - {w}")
    else:
        print("\nNo final report produced.")

    errors = final_state.get("errors", [])
    if errors:
        print("\nErrors encountered:")
        for e in errors:
            print(f"  - {e}")

    # --- Save JSON ---
    if args.save_json and final_report:
        output_path = Path(args.save_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(final_report, f, indent=2, default=str)
        logger.info("Report saved to %s", output_path)

    sys.exit(0 if status == "finalized" else 1)


if __name__ == "__main__":
    main()
