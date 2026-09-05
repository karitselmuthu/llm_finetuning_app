"""Dataset prep: chat-template + loss masking, group-aware split, leak/dup filtering."""
import hashlib


def build_labels(prompt_ids: list[int], response_ids: list[int], eos_token_id: int) -> list[int]:
    """Mask the prompt span so loss only trains on the response. Caller appends EOS."""
    response_ids = response_ids + [eos_token_id]
    return [-100] * len(prompt_ids) + response_ids


def assign_split(group_id: str, num_buckets: int = 10, test_buckets: int = 1) -> str:
    """Hash-bucket a group into train/test. Stable: new groups never reshuffle old ones."""
    bucket = int(hashlib.sha256(group_id.encode()).hexdigest(), 16) % num_buckets
    return "test" if bucket < test_buckets else "train"


def is_leaked(prompt: str, response: str) -> bool:
    """True if the response appears verbatim in the prompt (answer leakage)."""
    return response.strip() and response.strip() in prompt


def dedupe_key(example: dict) -> tuple:
    """Content key excluding provenance, so the same pair from two sources counts once."""
    return (example["prompt"], example["response"])


def demo():
    labels = build_labels(prompt_ids=[1, 2, 3], response_ids=[4, 5], eos_token_id=0)
    assert labels == [-100, -100, -100, 4, 5, 0]

    assert assign_split("passage-42") == assign_split("passage-42")  # stable

    assert is_leaked("Q: what is 2+2? A: 4", "4") is True
    assert is_leaked("Q: what is 2+2?", "4") is False

    a = {"prompt": "p", "response": "r", "source": "human"}
    b = {"prompt": "p", "response": "r", "source": "teacher"}
    assert dedupe_key(a) == dedupe_key(b)

    print("dataset_builder: ok")


if __name__ == "__main__":
    demo()
