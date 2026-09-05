"""Save/merge LoRA adapters into the base model."""


def merge_adapter_into_base(base_model_path: str, adapter_path: str, output_path: str) -> str:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_model = AutoModelForCausalLM.from_pretrained(base_model_path)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    merged = model.merge_and_unload()
    merged.save_pretrained(output_path)
    AutoTokenizer.from_pretrained(base_model_path).save_pretrained(output_path)
    return output_path


def resolve_merge_paths(base_model_path: str, adapter_path: str, output_root: str) -> dict:
    """Pure path logic, separated so it's testable without loading any model weights."""
    import os

    adapter_name = os.path.basename(os.path.normpath(adapter_path))
    return {
        "base_model_path": base_model_path,
        "adapter_path": adapter_path,
        "output_path": os.path.join(output_root, adapter_name),
    }


def demo():
    paths = resolve_merge_paths("base/llama-3.1-8b", "outputs/checkpoints/run-42", "outputs/merged_models")
    assert paths["output_path"] == "outputs/merged_models/run-42"
    print("checkpoint_utils: ok")


if __name__ == "__main__":
    demo()
