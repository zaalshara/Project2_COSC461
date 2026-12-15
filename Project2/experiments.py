import csv
import os
import sys

from reward_functions import REWARD_FUNCTIONS
from train import train

SEEDS = [42, 0, 7]
FOLDER = "experiment_results"


def summarise(path):
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))

    success = [int(row["Success"]) for row in rows]
    last = rows[-50:]

    return {
        "First success": success.index(1) + 1 if 1 in success else None,
        "Total successes": sum(success),
        "Success % (last 50)": 100 * sum(success[-50:]) / len(last),
        "Avg steps (last 50)": sum(int(r["Steps"]) for r in last) / len(last),
    }


def write_summary():
    table = []
    for name in REWARD_FUNCTIONS:
        for seed in SEEDS:
            path = f"{FOLDER}/{name}_seed{seed}.csv"
            if os.path.exists(path):
                table.append({"Reward system": name, "Seed": seed,
                              **summarise(path)})

    if not table:
        return

    with open(f"{FOLDER}/summary.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    os.makedirs(FOLDER, exist_ok=True)
    names = sys.argv[1:] or list(REWARD_FUNCTIONS)

    for name in names:
        for seed in SEEDS:
            print(f"\n=== {name} reward, seed {seed} ===")
            train(
                reward_function=REWARD_FUNCTIONS[name],
                model_path=f"{FOLDER}/{name}_seed{seed}.pth",
                csv_path=f"{FOLDER}/{name}_seed{seed}.csv",
                seed=seed,
            )

    write_summary()
