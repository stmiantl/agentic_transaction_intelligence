"""Run an autonomous data analysis on the transaction dataset.

Usage:
    python scripts/run_data_analysis.py
    python scripts/run_data_analysis.py --question "What features most distinguish fraud?"
    python scripts/run_data_analysis.py --save-json report.json --save-markdown report.md
    python scripts/run_data_analysis.py --verbose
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
        description="Run autonomous data analysis on the transaction dataset."
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Optional custom question to guide the analysis.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Path to save the structured analysis as JSON.",
    )
    parser.add_argument(
        "--save-markdown",
        type=str,
        default=None,
        help="Path to save the analysis as Markdown.",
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
    logger = logging.getLogger("run_data_analysis")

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

    # --- Validate data exists ---
    data_path = project_root / "data" / "interim" / "hi_small_trans_interim.parquet"
    if not data_path.exists():
        logger.error("Dataset not found: %s", data_path)
        logger.error("Run notebook 1 (EDA) first to generate the interim parquet.")
        sys.exit(1)

    # --- Reset run ID for fresh output directory ---
    from src.tools.data_analysis_tools import reset_run_id, _get_output_dir

    reset_run_id()

    # --- Build and run the agent ---
    from langchain_core.messages import HumanMessage
    from src.agents.data_analysis_agent import create_data_analysis_agent

    logger.info("Creating data analysis agent...")
    agent = create_data_analysis_agent()

    # Build the user message
    if args.question:
        user_message = (
            f"Analyze the transaction dataset and focus on this question: "
            f"{args.question}\n\n"
            f"Start by profiling the dataset, then run analyses relevant "
            f"to the question. Ground all findings in tool evidence."
        )
    else:
        user_message = (
            "Perform an exploratory analysis of the transaction dataset. "
            "Start by profiling the dataset, then identify the most important "
            "patterns, especially those relevant to fraud detection. "
            "Generate visualizations for your key findings."
        )

    logger.info("Starting data analysis...")
    result = agent.invoke({"messages": [HumanMessage(content=user_message)]})

    analysis = result.get("structured_response")
    if analysis is None:
        logger.error("Data analysis agent returned no structured response.")
        sys.exit(1)

    report = analysis.model_dump()

    # --- Display results ---
    output_dir = _get_output_dir()

    print("\n" + "=" * 70)
    print("DATA ANALYSIS REPORT")
    print("=" * 70)

    print(f"\n{report.get('dataset_summary', '')}")

    insights = report.get("key_insights", [])
    if insights:
        print(f"\n{'─' * 70}")
        print("KEY INSIGHTS")
        print(f"{'─' * 70}")
        for i, insight in enumerate(insights, 1):
            importance = insight.get("importance", "").upper()
            print(f"\n{i}. [{importance}] {insight.get('title', '')}")
            print(f"   {insight.get('finding', '')}")
            print(f"   Evidence: {insight.get('evidence', '')}")

    plots = report.get("plots", [])
    if plots:
        print(f"\n{'─' * 70}")
        print("VISUALIZATIONS")
        print(f"{'─' * 70}")
        for i, plot in enumerate(plots, 1):
            print(f"\n{i}. {plot.get('title', '')}")
            print(f"   {plot.get('path', '')}")
            print(f"   {plot.get('description', '')}")

    warnings = report.get("warnings", [])
    if warnings:
        print(f"\n{'─' * 70}")
        print("WARNINGS")
        print(f"{'─' * 70}")
        for w in warnings:
            print(f"  - {w}")

    followups = report.get("recommended_followups", [])
    if followups:
        print(f"\n{'─' * 70}")
        print("RECOMMENDED FOLLOW-UP ANALYSIS")
        print(f"{'─' * 70}")
        for f in followups:
            print(f"  - {f}")

    print(f"\n{'─' * 70}")
    print(f"Output directory: {output_dir}")
    print("=" * 70)

    # --- Save JSON ---
    if args.save_json:
        output_path = Path(args.save_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info("JSON report saved to %s", output_path)

    # --- Save Markdown ---
    if args.save_markdown:
        md_path = Path(args.save_markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_lines = [
            "# Data Analysis Report\n",
            f"\n{report.get('dataset_summary', '')}\n",
        ]
        if insights:
            md_lines.append("\n## Key Insights\n")
            for i, insight in enumerate(insights, 1):
                importance = insight.get("importance", "")
                md_lines.append(
                    f"\n### {i}. {insight.get('title', '')} [{importance}]\n"
                )
                md_lines.append(f"\n{insight.get('finding', '')}\n")
                md_lines.append(
                    f"\n**Evidence:** {insight.get('evidence', '')}\n"
                )
        if plots:
            md_lines.append("\n## Visualizations\n")
            for i, plot in enumerate(plots, 1):
                md_lines.append(f"\n### {i}. {plot.get('title', '')}\n")
                md_lines.append(
                    f"\n![{plot.get('title', '')}]({plot.get('path', '')})\n"
                )
                md_lines.append(f"\n{plot.get('description', '')}\n")
        if warnings:
            md_lines.append("\n## Warnings\n")
            for w in warnings:
                md_lines.append(f"- {w}\n")
        if followups:
            md_lines.append("\n## Recommended Follow-Up\n")
            for f in followups:
                md_lines.append(f"- {f}\n")

        with open(md_path, "w") as fp:
            fp.writelines(md_lines)
        logger.info("Markdown report saved to %s", md_path)

    logger.info("Analysis completed. Output directory: %s", output_dir)
    sys.exit(0)


if __name__ == "__main__":
    main()
