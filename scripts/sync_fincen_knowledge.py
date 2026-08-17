"""Sync the FinCEN knowledge base (scrape → parse → chunk → embed → store).

Usage:
    python scripts/sync_fincen_knowledge.py
    python scripts/sync_fincen_knowledge.py --force
    python scripts/sync_fincen_knowledge.py --status
    python scripts/sync_fincen_knowledge.py --verbose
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
        description="Sync FinCEN Financial Trend Analysis reports into the knowledge base."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingestion of all documents, even if unchanged.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show current sync status and exit.",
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
    logger = logging.getLogger("sync_fincen")

    # --- Status mode ---
    if args.status:
        from src.rag.ingest import get_sync_status

        status = get_sync_status()
        print("\n" + "=" * 50)
        print("FINCEN KNOWLEDGE BASE STATUS")
        print("=" * 50)
        print(f"\nIndex exists: {status['has_index']}")
        print(f"Documents indexed: {status['indexed_documents']}")
        if status["document_urls"]:
            print("\nIndexed documents:")
            for url in status["document_urls"]:
                print(f"  - {url}")
        print()
        sys.exit(0)

    # --- Validate environment ---
    import os

    openai_key = os.environ.get("OPENAI_API_KEY")
    if not openai_key:
        logger.error(
            "OPENAI_API_KEY environment variable is not set. "
            "OpenAI embeddings require an API key. "
            "Set it in .env or your shell."
        )
        sys.exit(1)

    # --- Run ingestion ---
    from src.rag.ingest import ingest_fincen_reports

    logger.info("Starting FinCEN knowledge base sync%s...", " (force)" if args.force else "")

    try:
        result = ingest_fincen_reports(force=args.force)
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc)
        sys.exit(1)

    # --- Display results ---
    print("\n" + "=" * 50)
    print("FINCEN KNOWLEDGE BASE SYNC COMPLETE")
    print("=" * 50)
    print(f"\nReports discovered:    {result.total_discovered}")
    print(f"Newly ingested:        {result.newly_ingested}")
    print(f"Skipped (unchanged):   {result.skipped_unchanged}")
    print(f"Failed:                {result.failed}")
    print(f"Total chunks stored:   {result.total_chunks}")

    if result.errors:
        print("\nErrors:")
        for err in result.errors:
            print(f"  - {err}")

    print()
    sys.exit(0 if result.failed == 0 else 1)


if __name__ == "__main__":
    main()
