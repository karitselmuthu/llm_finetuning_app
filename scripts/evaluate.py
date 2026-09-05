#!/usr/bin/env python
"""3-leg eval: reference metrics, judge-vs-base, judge-vs-frontier. --limit caps eval set size (cost control)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.llm_judge import judge_pair, win_rate
from eval.reference_metrics import is_length_healthy, rouge_l
from utils.logger import get_logger

log = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="JSONL: prompt, prediction, reference")
    parser.add_argument("--limit", type=int, default=None, help="cap number of examples evaluated")
    args = parser.parse_args()

    log.info("predictions=%s limit=%s", args.predictions, args.limit)
    raise NotImplementedError("load predictions JSONL, call rouge_l/is_length_healthy + judge_pair vs base/frontier")


if __name__ == "__main__":
    main()
