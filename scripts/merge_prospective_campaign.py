"""Verify and merge all shards of a frozen prospective final campaign."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cora.reconfiguration.prospective_merge import merge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--shards", required=True, nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = merge(args.config, args.shards, args.output)
    print(f"Merged {len(result['shards'])} verified shards, {result['results_count']} analyses; output: {args.output}")


if __name__ == "__main__":
    main()
