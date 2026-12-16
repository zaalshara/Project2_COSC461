import csv
import os
 
import numpy as np
import torch
 
from dqn import DQN
from environment import create_environment
from reward_functions import REWARD_FUNCTIONS
 
SEEDS = [42, 0, 7]
FOLDER = "experiment_results"
EPISODES = 100
 
 
def evaluate_model(model_path, episodes=EPISODES, seed=0):
    env = create_environment(render=False)
    model = DQN(env.observation_space.shape[0], env.action_space.n)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
 
    rewards, steps_list, successes = [], [], []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        total_reward, steps, done, terminated = 0, 0, False, False
 
        while not done:
            with torch.no_grad():
                action = model(torch.tensor(state, dtype=torch.float32)).argmax().item()
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
 
        rewards.append(total_reward)
        steps_list.append(steps)
        successes.append(int(terminated))
 
    env.close()
    return {
        "Success %": 100 * np.mean(successes),
        "Avg reward": np.mean(rewards),
        "Avg steps": np.mean(steps_list),
    }
 
 
def main():
    table = []
    for name in REWARD_FUNCTIONS:
        for seed in SEEDS:
            path = os.path.join(FOLDER, f"{name}_seed{seed}.pth")
            if not os.path.exists(path):
                print(f"Missing: {path}")
                continue
            result = evaluate_model(path)
            table.append({"Reward system": name, "Seed": seed,
                          **{k: round(float(v), 2) for k, v in result.items()}})
 
    if not table:
        print(f"No models found in {FOLDER}/. Run experiments.py first.")
        return
 
    header = list(table[0].keys())
    print(" | ".join(f"{h:>14}" for h in header))
    for row in table:
        print(" | ".join(f"{str(row[h]):>14}" for h in header))
 
    print("\nAverage per reward system:")
    for name in REWARD_FUNCTIONS:
        rows = [r for r in table if r["Reward system"] == name]
        if rows:
            print(f"{name:>10}: success {np.mean([r['Success %'] for r in rows]):.1f}% | "
                  f"reward {np.mean([r['Avg reward'] for r in rows]):.1f} | "
                  f"steps {np.mean([r['Avg steps'] for r in rows]):.1f}")
 
    with open(os.path.join(FOLDER, "evaluation.csv"), "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=header)
        writer.writeheader()
        writer.writerows(table)
 
 
if __name__ == "__main__":
    main()