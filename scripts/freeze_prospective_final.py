"""Create a final protocol from a completed pilot, without running experiments."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cora.reconfiguration.prospective_final_protocol import make_protocol, write_protocol
from cora.reconfiguration.prospective_calibrated import calibrate_pilot
from run_prospective_campaign import sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--jaxnav-effect", type=float, default=0.05,
                        help="Conventional absolute regret effect, not validated by authors (default: 0.05)")
    parser.add_argument("--brasier-effect", type=float, default=0.01,
                        help="Conventional absolute normalised regret effect, not validated by authors (default: 0.01)")
    parser.add_argument("--minimum-scenes", type=int, default=30)
    parser.add_argument("--maximum-scenes", type=int, default=100)
    args = parser.parse_args()
    protocol = make_protocol(args.pilot_manifest, sources(), jaxnav_effect=args.jaxnav_effect,
                             brasier_effect=args.brasier_effect, minimum_scenes=args.minimum_scenes,
                             maximum_scenes=args.maximum_scenes)
    protocol["secondary_calibration"] = calibrate_pilot(Path(args.pilot_manifest).resolve().parent)
    write_protocol(args.output, protocol)
    sizing = protocol["sample_size_basis"]
    print(f"Protocol created: {args.output}; {sizing['selected_scenes_per_group']} scenes per group.")
    print("Power is NOT guaranteed; check pilot size, unestimable variances, cap, and resources before execution.")


if __name__ == "__main__":
    main()
