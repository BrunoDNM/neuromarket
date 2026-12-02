"""Command-line entry points for ingestion and experiments."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="neuromarket", description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    ingest = command.add_parser("ingest")
    ingest.add_argument("--raw", type=Path, default=Path("data/raw"))
    ingest.add_argument("--manifest", type=Path, default=Path("configs/mendeley-v2.json"))
    ingest.add_argument("--output", type=Path, default=Path("data/processed"))
    experiment = command.add_parser("experiment")
    experiment.add_argument("--data", type=Path, default=Path("data/processed"))
    experiment.add_argument("--config", type=Path, default=Path("configs/primary.json"))
    experiment.add_argument("--output", type=Path, default=Path("results/primary"))
    args = parser.parse_args()
    if args.command == "ingest":
        from neuromarket.data.igt import ingest

        print(json.dumps(ingest(args.raw, args.manifest, args.output), indent=2))
    else:
        from neuromarket.experiments.run import run

        print(run(args.data, args.config, args.output).to_string(index=False))


if __name__ == "__main__":
    main()
