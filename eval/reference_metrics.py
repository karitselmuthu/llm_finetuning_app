"""Reference metrics: cheap length-ratio check plus BLEU/ROUGE/perplexity (blind to correctness)."""


def length_ratio(prediction: str, reference: str) -> float:
    """Outside 0.4-2.5: >>1 missing EOS, <<1 collapse to terse/empty responses."""
    ref_len = len(reference.split())
    if ref_len == 0:
        return float("inf") if prediction.strip() else 1.0
    return len(prediction.split()) / ref_len


def is_length_healthy(prediction: str, reference: str) -> bool:
    ratio = length_ratio(prediction, reference)
    return 0.4 <= ratio <= 2.5


def rouge_l(prediction: str, reference: str) -> float:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return scorer.score(reference, prediction)["rougeL"].fmeasure


def demo():
    assert length_ratio("a b c d", "a b") == 2.0
    assert is_length_healthy("a b c", "a b c d") is True
    assert is_length_healthy("a b c d e f g h i j k l m n o p", "a b") is False  # runaway gen
    assert is_length_healthy("", "a b c d e") is False  # collapse

    print("reference_metrics: ok")


if __name__ == "__main__":
    demo()
