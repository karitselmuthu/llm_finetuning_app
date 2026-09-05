"""Single config-driven Trainer: method (lora/qlora) selects peft/quantization config, not code path."""


def build_peft_config(method_cfg: dict):
    from peft import LoraConfig

    return LoraConfig(
        r=method_cfg["r"],
        lora_alpha=method_cfg["lora_alpha"],
        lora_dropout=method_cfg["lora_dropout"],
        target_modules=method_cfg["target_modules"],
    )


def build_quant_config(method_cfg: dict):
    if not method_cfg.get("load_in_4bit"):
        return None
    from transformers import BitsAndBytesConfig
    import torch

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=method_cfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, method_cfg["bnb_4bit_compute_dtype"]),
    )


def merge_configs(base_cfg: dict, method_cfg: dict, preset: str | None = None) -> dict:
    merged = {**base_cfg, **method_cfg}
    if preset:
        merged.update(method_cfg.get("presets", {}).get(preset, {}))
    return merged


def demo():
    base = {"learning_rate": 2e-4, "num_epochs": 3}
    lora = {"method": "lora", "r": 16, "lora_alpha": 32, "presets": {"smoke": {"r": 4}}}

    merged = merge_configs(base, lora)
    assert merged["r"] == 16 and merged["learning_rate"] == 2e-4

    smoke = merge_configs(base, lora, preset="smoke")
    assert smoke["r"] == 4

    assert build_quant_config({"load_in_4bit": False}) is None

    print("trainer: ok")


if __name__ == "__main__":
    demo()
