#!/usr/bin/env python
"""Single training entrypoint. --config selects method (lora.yaml/qlora.yaml); --smoke for a fast local check."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from models.trainer import build_peft_config, build_quant_config, merge_configs
from utils.logger import get_logger

log = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to lora.yaml or qlora.yaml")
    parser.add_argument("--base-config", default="config/base_config.yaml")
    parser.add_argument("--smoke", action="store_true", help="use the 'smoke' preset, tiny run")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    base_cfg = yaml.safe_load(Path(args.base_config).read_text())
    method_cfg = yaml.safe_load(Path(args.config).read_text())
    cfg = merge_configs(base_cfg, method_cfg, preset="smoke" if args.smoke else None)
    if args.max_steps:
        cfg["max_steps"] = args.max_steps

    log.info("Resolved training config: %s", cfg)
    build_peft_config(cfg)
    build_quant_config(cfg)
    raise NotImplementedError("wire up transformers.Trainer here once a model_name is set in base_config.yaml")


if __name__ == "__main__":
    main()
