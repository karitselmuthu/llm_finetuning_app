"""Provider error taxonomy + failover: transient=retry, permanent=failover, refusal=surface, exhausted=raise."""
from typing import Callable


class ProviderError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind  # "transient" | "permanent" | "refusal"


class ExhaustedError(Exception):
    def __init__(self, attempts: list[str]):
        super().__init__(f"All providers exhausted: {attempts}")
        self.attempts = attempts


class FailoverRouter:
    def __init__(self, providers: list[Callable[[str], str]], base_backoff: float = 1.0, sleep=lambda s: None):
        self.providers = providers
        self.base_backoff = base_backoff
        self.sleep = sleep

    def complete(self, prompt: str, max_retries: int = 3) -> str:
        attempts = []
        for provider in self.providers:
            for attempt in range(max_retries):
                try:
                    return provider(prompt)
                except ProviderError as e:
                    attempts.append(f"{provider}: {e.kind}")
                    if e.kind == "refusal":
                        raise  # never silently reroute a refusal
                    if e.kind == "permanent":
                        break  # fail over immediately, no retry
                    self.sleep(self.base_backoff * (2 ** attempt))
        raise ExhaustedError(attempts)


def demo():
    calls = []

    def flaky(prompt):
        calls.append(prompt)
        if len(calls) < 2:
            raise ProviderError("transient", "429")
        return "ok"

    delays = []
    result = FailoverRouter(providers=[flaky], base_backoff=1.0, sleep=delays.append).complete("x")
    assert result == "ok"
    assert delays == [1.0]

    def always_permanent(prompt):
        raise ProviderError("permanent", "401")

    def backup(prompt):
        return "backup-ok"

    result = FailoverRouter(providers=[always_permanent, backup]).complete("x")
    assert result == "backup-ok"

    def refuses(prompt):
        raise ProviderError("refusal", "policy decline")

    try:
        FailoverRouter(providers=[refuses]).complete("x")
        assert False, "refusal must not be swallowed"
    except ProviderError as e:
        assert e.kind == "refusal"

    print("providers: ok")


if __name__ == "__main__":
    demo()
