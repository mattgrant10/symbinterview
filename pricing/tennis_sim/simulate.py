"""Sample game paths independently of the exact dynamic programme."""
from collections import Counter
from random import Random


def simulate_sets(hold_a, hold_b, *, first="A", tiebreak_a=0.5, draws=20000, seed=42):
    if first not in ("A", "B") or draws < 1:
        raise ValueError("Choose A or B to serve first and a positive number of draws")
    if not all(0 <= p <= 1 for p in (hold_a, hold_b, tiebreak_a)):
        raise ValueError("Invalid probability")
    rng = Random(seed)
    counts = Counter()
    for _ in range(draws):
        a = b = 0
        serves_a = first == "A"
        while max(a, b) < 6 or abs(a - b) < 2:
            tiebreak = a == b == 6
            prob_a = tiebreak_a if tiebreak else (hold_a if serves_a else 1 - hold_b)
            if rng.random() < prob_a:
                a += 1
            else:
                b += 1
            if tiebreak:
                break
            serves_a = not serves_a
        counts[f"{a}-{b}"] += 1
    return {score: n / draws for score, n in sorted(counts.items())}
