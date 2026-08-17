"""Query the FinCEN knowledge base using the RAG agent.

Usage:
    python scripts/run_fincen_rag.py --query "What are common ransomware payment patterns?"
    python scripts/run_fincen_rag.py --query "Red flags for elder financial exploitation"
    python scripts/run_fincen_rag.py --query "BEC typologies" --save-json report.json
    python scripts/run_fincen_rag.py --query "..." --save-markdown report.md --verbose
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
        description="Query the FinCEN knowledge base for AML typologies and regulatory context."
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Natural language query about AML typologies, red flags, or FinCEN guidance.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Path to save the structured result as JSON.",
    )
    parser.add_argument(
        "--save-markdown",
        type=str,
        default=None,
        help="Path to save the result as Markdown.",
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
    logger = logging.getLogger("run_fincen_rag")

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

    openai_key = os.environ.get("OPENAI_API_KEY")
    if not openai_key:
        logger.error(
            "OPENAI_API_KEY environment variable is not set. "
            "The FinCEN RAG agent requires OpenAI embeddings."
        )
        sys.exit(1)

    # --- Verify knowledge base exists ---
    from src.rag.ingest import get_sync_status

    status = get_sync_status()
    if not status["has_index"]:
        logger.error(
            "FinCEN knowledge base is empty. "
            "Run 'python scripts/sync_fincen_knowledge.py' first."
        )
        sys.exit(1)

    logger.info(
        "Knowledge base has %d indexed documents", status["indexed_documents"]
    )

    # --- Build and run the agent ---
    from langchain_core.messages import HumanMessage
    from src.agents.fincen_rag_agent import create_fincen_rag_agent

    logger.info("Creating FinCEN RAG agent...")
    agent = create_fincen_rag_agent()

    user_message = (
        f"Research the following topic using the FinCEN knowledge base:\n\n"
        f"{args.query}\n\n"
        f"Search for relevant FinCEN reports, then synthesize the findings "
        f"with proper source citations."
    )

    logger.info("Querying: %s", args.query)
    result = agent.invoke({"messages": [HumanMessage(content=user_message)]})

    analysis = result.get("structured_response")
    if analysis is None:
        logger.error("FinCEN RAG agent returned no structured response.")
        sys.exit(1)

    report = analysis.model_dump()

    # --- Display results ---
    print("\n" + "=" * 70)
    print("FINCEN KNOWLEDGE BASE REPORT")
    print("=" * 70)

    print(f"\nQuery: {report.get('query_summary', '')}")

    insights = report.get("insights", [])
    if insights:
        print(f"\n{'─' * 70}")
        print("INSIGHTS")
        print(f"{'─' * 70}")
        for i, insight in enumerate(insights, 1):
            print(f"\n{i}. {insight.get('heading', '')}")
            print(f"   {insight.get('content', '')}")
            sources = insight.get("sources", [])
            if sources:
                for src in sources:
                    print(f"   ↳ {src.get('title', '')} ({src.get('date', 'n.d.')})")

    typologies = report.get("typologies", [])
    if typologies:
        print(f"\n{'─' * 70}")
        print("RELEVANT TYPOLOGIES")
        print(f"{'─' * 70}")
        for t in typologies:
            print(f"  • {t}")

    red_flags = report.get("red_flags", [])
    if red_flags:
        print(f"\n{'─' * 70}")
        print("RED FLAG INDICATORS")
        print(f"{'─' * 70}")
        for rf in red_flags:
            print(f"  ⚑ {rf}")

    sources = report.get("sources", [])
    if sources:
        print(f"\n{'─' * 70}")
        print("SOURCES CONSULTED")
        print(f"{'─' * 70}")
        for s in sources:
            print(f"  [{s.get('topic', '')}] {s.get('title', '')} ({s.get('date', 'n.d.')})")
            print(f"    {s.get('url', '')}")

    limitations = report.get("limitations", "")
    if limitations:
        print(f"\n{'─' * 70}")
        print("LIMITATIONS")
        print(f"{'─' * 70}")
        print(f"  {limitations}")

    print("\n" + "=" * 70)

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
            "# FinCEN Knowledge Base Report\n",
            f"\n**Query:** {report.get('query_summary', '')}\n",
        ]
        if insights:
            md_lines.append("\n## Insights\n")
            for i, insight in enumerate(insights, 1):
                md_lines.append(f"\n### {i}. {insight.get('heading', '')}\n")
                md_lines.append(f"\n{insight.get('content', '')}\n")
                sources_i = insight.get("sources", [])
                if sources_i:
                    md_lines.append("\n**Sources:**\n")
                    for src in sources_i:
                        md_lines.append(
                            f"- [{src.get('title', '')}]({src.get('url', '')}) "
                            f"({src.get('date', 'n.d.')})\n"
                        )
        if typologies:
            md_lines.append("\n## Relevant Typologies\n")
            for t in typologies:
                md_lines.append(f"- {t}\n")
        if red_flags:
            md_lines.append("\n## Red Flag Indicators\n")
            for rf in red_flags:
                md_lines.append(f"- {rf}\n")
        if sources:
            md_lines.append("\n## Sources Consulted\n")
            for s in sources:
                md_lines.append(
                    f"- [{s.get('title', '')}]({s.get('url', '')}) "
                    f"[{s.get('topic', '')}] ({s.get('date', 'n.d.')})\n"
                )
        if limitations:
            md_lines.append("\n## Limitations\n")
            md_lines.append(f"\n{limitations}\n")

        with open(md_path, "w") as fp:
            fp.writelines(md_lines)
        logger.info("Markdown report saved to %s", md_path)

    sys.exit(0)


if __name__ == "__main__":
    main()
