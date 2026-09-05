"""Model/tokenizer loading. Picks dtype by device: MPS->fp32 (fp16 NaNs on MPS), CUDA->bf16."""


def resolve_dtype(has_mps: bool, has_cuda: bool) -> str:
    if has_cuda:
        return "bfloat16"
    if has_mps:
        return "float32"
    return "float32"


def load_model(model_name: str, has_mps: bool, has_cuda: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, resolve_dtype(has_mps, has_cuda))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    return model, tokenizer


def demo():
    assert resolve_dtype(has_mps=True, has_cuda=False) == "float32"
    assert resolve_dtype(has_mps=False, has_cuda=True) == "bfloat16"
    assert resolve_dtype(has_mps=False, has_cuda=False) == "float32"
    print("base_loader: ok")


if __name__ == "__main__":
    demo()
