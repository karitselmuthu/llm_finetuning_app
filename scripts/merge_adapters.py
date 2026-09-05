#!/usr/bin/env python
"""Merge a trained LoRA/QLoRA adapter into its base model for standalone deployment."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.checkpoint_utils import merge_adapter_into_base, resolve_merge_paths
from utils.logger import get_logger

log = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True, help="path under outputs/checkpoints/")
    parser.add_argument("--output-root", default="outputs/merged_models")
    args = parser.parse_args()

    paths = resolve_merge_paths(args.base_model, args.adapter, args.output_root)
    log.info("Merging %s", paths)
    merge_adapter_into_base(**paths)


if __name__ == "__main__":
    main()
