import os
 
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
from reward_functions import REWARD_FUNCTIONS
 
SEEDS = [42, 0, 7]
FOLDER = "experiment_results"
OUT = os.path.join(FOLDER, "graphs")
WINDOW = 20
COLORS = {"default": "tab:blue", "momentum": "tab:orange", "position": "tab:green"}
 
 
def load_runs():
    """Return {system: {seed: DataFrame}} for every CSV that exists."""
    runs = {}
    for name in REWARD_FUNCTIONS:
        for seed in SEEDS:
            path = os.path.join(FOLDER, f"{name}_seed{seed}.csv")
            if os.path.exists(path):
                runs.setdefault(name, {})[seed] = pd.read_csv(path)
            else:
                print(f"Missing: {path}")
    return runs
 
 
def rolling(series):
    return series.rolling(WINDOW, min_periods=1).mean()
 
 
def plot_average_curves(runs, column, ylabel, title, filename, as_percent=False):
    """One line per system: mean over seeds, shaded min-max band."""
    fig, ax = plt.subplots(figsize=(9, 5))
    scale = 100 if as_percent else 1
 
    for name, seeds in runs.items():
        curves = np.array([rolling(df[column]).to_numpy() * scale
                           for df in seeds.values()])
        episodes = next(iter(seeds.values()))["Episode"].to_numpy()
        n = min(len(episodes), curves.shape[1])
        mean = curves.mean(axis=0)[:n]
 
        ax.plot(episodes[:n], mean, label=f"{name} ({len(seeds)} seeds)",
                color=COLORS[name], linewidth=2)
        ax.fill_between(episodes[:n], curves.min(axis=0)[:n],
                        curves.max(axis=0)[:n], color=COLORS[name], alpha=0.15)
 
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}\n({WINDOW}-episode rolling average, band = min/max across seeds)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=150)
    return fig
 
 
def plot_per_seed(runs, column, ylabel, filename, as_percent=False):
    """One panel per system, one line per seed."""
    fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 4.5),
                             sharey=True, squeeze=False)
    scale = 100 if as_percent else 1
 
    for ax, (name, seeds) in zip(axes[0], runs.items()):
        for seed, df in seeds.items():
            ax.plot(df["Episode"], rolling(df[column]) * scale, label=f"seed {seed}")
        ax.set_title(name)
        ax.set_xlabel("Episode")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0][0].set_ylabel(ylabel)
    fig.suptitle(f"{ylabel} per seed ({WINDOW}-episode rolling average)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=150)
    return fig
 
 
def plot_final_success(runs):
    """Bar chart: success % over the last 50 episodes, with each seed as a dot."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (name, seeds) in enumerate(runs.items()):
        values = [100 * df["Success"].tail(50).mean() for df in seeds.values()]
        ax.bar(i, np.mean(values), color=COLORS[name], alpha=0.6)
        ax.scatter([i] * len(values), values, color="black", zorder=3, s=25)
 
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(runs.keys())
    ax.set_ylabel("Success % (last 50 episodes)")
    ax.set_ylim(0, 105)
    ax.set_title("Final success rate by reward system\n(bar = mean, dots = individual seeds)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "final_success.png"), dpi=150)
    return fig
 
 
def plot_first_success(runs):
    """Bar chart: episode of the first success (lower = learns faster)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (name, seeds) in enumerate(runs.items()):
        values = []
        for df in seeds.values():
            hits = df.index[df["Success"] == 1]
            if len(hits):
                values.append(int(df.loc[hits[0], "Episode"]))
        if values:
            ax.bar(i, np.mean(values), color=COLORS[name], alpha=0.6)
            ax.scatter([i] * len(values), values, color="black", zorder=3, s=25)
 
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(runs.keys())
    ax.set_ylabel("Episode of first success")
    ax.set_title("How quickly each reward system first reached the goal\n(bar = mean, dots = individual seeds)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "first_success.png"), dpi=150)
    return fig
 
 
def print_summary(runs):
    rows = []
    for name, seeds in runs.items():
        for seed, df in seeds.items():
            hits = df.index[df["Success"] == 1]
            rows.append({
                "System": name,
                "Seed": seed,
                "First success": int(df.loc[hits[0], "Episode"]) if len(hits) else None,
                "Total successes": int(df["Success"].sum()),
                "Success % (last 50)": round(100 * df["Success"].tail(50).mean(), 1),
                "Avg reward (last 50)": round(df["Reward"].tail(50).mean(), 1),
                "Avg steps (last 50)": round(df["Steps"].tail(50).mean(), 1),
            })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
 
    print("\nAverages per system:")
    print(table.drop(columns="Seed").groupby("System").mean(numeric_only=True)
          .round(1).to_string())
 
 
def main(show=True):
    os.makedirs(OUT, exist_ok=True)
    runs = load_runs()
    if not runs:
        print(f"No CSV files found in {FOLDER}/. Run experiments.py first.")
        return
 
    print_summary(runs)
 
    plot_average_curves(runs, "Success", "Success rate (%)",
                        "Success rate during training", "success_rate.png",
                        as_percent=True)
    plot_average_curves(runs, "Reward", "Reward per episode",
                        "Reward during training", "reward.png")
    plot_per_seed(runs, "Success", "Success rate (%)", "success_per_seed.png",
                  as_percent=True)
    plot_per_seed(runs, "Reward", "Reward per episode", "reward_per_seed.png")
    plot_final_success(runs)
    plot_first_success(runs)
 
    print(f"\nGraphs saved to {OUT}/")
    if show:
        plt.show()
 
 
if __name__ == "__main__":
    main()