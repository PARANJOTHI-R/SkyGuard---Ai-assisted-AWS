"""
SkyGuard AI — Full Pipeline Orchestrator
========================================
Regenerates all derived SkyGuard datasets (Phases 2–8, plus optional Phase 10)
from the tracked raw Parquet files in Tamilnadu_dataset/.

Usage:
    python skyguard/run_pipeline.py
    python skyguard/run_pipeline.py --with-phase10
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SKYGUARD_DIR = Path(__file__).resolve().parent

PHASES = [
    ("Phase 2: Normalization", SKYGUARD_DIR / "src" / "normalize.py"),
    ("Phase 3: Feature Engineering", SKYGUARD_DIR / "src" / "features.py"),
    ("Phase 4: Physics Rule Layer", SKYGUARD_DIR / "src" / "physics.py"),
    ("Phase 5: Statistical Detector", SKYGUARD_DIR / "src" / "statistical.py"),
    ("Phase 6: Peer Consensus Detector", SKYGUARD_DIR / "src" / "peer.py"),
    ("Phase 7: Multi-Layer Fusion", SKYGUARD_DIR / "src" / "fusion.py"),
    ("Phase 8: Station Health & Trust", SKYGUARD_DIR / "src" / "health.py"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate all SkyGuard pipeline outputs")
    parser.add_argument(
        "--with-phase10",
        action="store_true",
        help="Also re-run Phase 10 synthetic fault-injection evaluation",
    )
    args = parser.parse_args()

    steps = list(PHASES)
    if args.with_phase10:
        steps.append(("Phase 10: Fault-Injection Evaluation", SKYGUARD_DIR / "phase10" / "evaluator.py"))

    for label, script in steps:
        print(f"\n>>> Running {label} ({script.relative_to(SKYGUARD_DIR)}) ...")
        subprocess.run([sys.executable, str(script)], cwd=str(SKYGUARD_DIR), check=True)

    print("\nAll SkyGuard pipeline stages completed successfully.")


if __name__ == "__main__":
    main()
