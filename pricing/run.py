from tennis_sim import SetModel
from tennis_sim.simulate import simulate_sets


if __name__ == "__main__":
    exact = SetModel().compute_set_distribution(0.79, 0.64)
    sample = simulate_sets(0.79, 0.64)
    print("Score    Exact   Sample")
    for score, p in exact.items():
        print(f"{score:5} {p:8.4f} {sample.get(score, 0):8.4f}")
