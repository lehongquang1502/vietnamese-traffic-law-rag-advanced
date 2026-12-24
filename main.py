import argparse
from pathlib import Path

from dotenv import load_dotenv

from src.config import ROOT
from src.ingestion.store import ingest


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Vietnamese legal retrieval")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("ingest")
    add.add_argument("source", type=Path)
    add.add_argument("document_id")
    ask = commands.add_parser("ask")
    ask.add_argument("query")
    ask.add_argument("--document", help="Restrict results to one document ID")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--ragas", action="store_true")
    for command in (ask, evaluate):
        command.add_argument("--backend", choices=["local", "bge"], default="local")
        command.add_argument("--gemini", action="store_true")
    args = parser.parse_args()
    if args.command == "ingest":
        print(ingest(args.source, args.document_id))
        return
    if args.command == "evaluate":
        from src.evaluation.compare_baselines import compare

        compare(args.backend, args.gemini or args.ragas, args.ragas)
        return
    from src.pipeline import Pipeline

    result, _ = Pipeline(args.backend, document_id=args.document).ask(
        args.query, args.gemini
    )
    print(result)


if __name__ == "__main__":
    main()
