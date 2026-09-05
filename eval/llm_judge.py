"""Judge vs base / judge vs frontier, with position-bias control (swap order, require agreement)."""
from typing import Callable, Literal

Verdict = Literal["a", "b", "tie", "inconsistent"]


def judge_pair(
    prompt: str,
    answer_a: str,
    answer_b: str,
    judge_fn: Callable[[str, str, str], Literal["a", "b", "tie"]],
) -> Verdict:
    """Runs the comparison twice with order swapped; disagreement -> 'inconsistent'."""
    first = judge_fn(prompt, answer_a, answer_b)
    swapped = judge_fn(prompt, answer_b, answer_a)
    swapped_normalized = {"a": "b", "b": "a", "tie": "tie"}[swapped]

    if first == "tie" and swapped_normalized == "tie":
        return "tie"
    if first == swapped_normalized:
        return first
    return "inconsistent"


def win_rate(verdicts: list[Verdict], candidate: Literal["a", "b"]) -> dict:
    """Win rate over decisive verdicts only, plus the inconsistency rate as a reliability signal."""
    decisive = [v for v in verdicts if v != "inconsistent"]
    inconsistent = len(verdicts) - len(decisive)
    wins = sum(1 for v in decisive if v == candidate)
    return {
        "win_rate": wins / len(decisive) if decisive else None,
        "inconsistency_rate": inconsistent / len(verdicts) if verdicts else 0.0,
        "reliable": (inconsistent / len(verdicts) if verdicts else 1.0) < 0.30,
    }


def demo():
    always_a = lambda prompt, a, b: "a"
    assert judge_pair("p", "x", "y", always_a) == "inconsistent"  # position bias caught

    consistent = lambda prompt, a, b: "a" if a == "better" else "b"
    assert judge_pair("p", "better", "worse", consistent) == "a"

    always_tie = lambda prompt, a, b: "tie"
    assert judge_pair("p", "x", "y", always_tie) == "tie"

    stats = win_rate(["a", "a", "inconsistent", "b"], candidate="a")
    assert abs(stats["win_rate"] - 2 / 3) < 1e-9
    assert stats["reliable"] is True

    print("llm_judge: ok")


if __name__ == "__main__":
    demo()
