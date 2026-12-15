import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import csv

from dqn import DQN
from environment import create_environment

def train(
    episodes=500,
    reward_function=None,
    epsilon_decay=0.995,
    model_path="dqn_model.pth",
    csv_path="training_results.csv",
    seed=42
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = create_environment(render=False)
    env.action_space.seed(seed)

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    model = DQN(state_size, action_size)
    target_model = DQN(state_size, action_size)

    target_model.load_state_dict(model.state_dict())
    target_model.eval()

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.SmoothL1Loss()

    gamma = 0.99
    epsilon = 1.0
    epsilon_min = 0.01
    batch_size = 64

    memory = deque(maxlen=50000)

    results = []
    total_steps = 0

    max_repeat = 20
    repeat_left = 0
    random_action = 0

    n_step = 3
    recent = deque()

    for episode in range(episodes):

        state, _ = env.reset(
            seed=seed if episode == 0 else None
        )

        total_reward = 0
        total_training_reward = 0
        done = False
        terminated = False
        steps = 0
        repeat_left = 0

        while not done:
            if repeat_left > 0:
                action = random_action
                repeat_left -= 1

            elif random.random() < epsilon / 5:
                random_action = int(env.action_space.sample())
                action = random_action
                repeat_left = random.randint(1, max_repeat) - 1

            else:
                state_tensor = torch.tensor(
                    state, dtype=torch.float32
                )

                with torch.no_grad():
                    q_values = model(state_tensor)

                action = torch.argmax(q_values).item()

            next_state, reward, terminated, truncated, _ = (
                env.step(action)
            )

            done = terminated or truncated
            
            training_reward = reward

            if reward_function is not None:
                training_reward = reward_function(
                    state,
                    next_state,
                    reward,
                    terminated
                )

            recent.append((state.copy(), action, training_reward))

            while recent and (done or len(recent) == n_step):
                n_reward = sum(
                    gamma ** i * item[2] for i, item in enumerate(recent)
                )
                first_state, first_action, _ = recent[0]

                memory.append((
                    first_state,
                    first_action,
                    n_reward,
                    next_state.copy(),
                    terminated,
                    gamma ** len(recent)
                ))
                recent.popleft()

            state = next_state
            total_reward += reward
            total_training_reward += training_reward
            steps += 1
            total_steps += 1

            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)

                states, actions, rewards, next_states, terminals, discounts = (
                    zip(*batch)
                )

                states = torch.tensor(
                    np.array(states), dtype=torch.float32
                )

                actions = torch.tensor(
                    actions, dtype=torch.long
                )

                rewards = torch.tensor(
                    rewards, dtype=torch.float32
                )

                next_states = torch.tensor(
                    np.array(next_states),
                    dtype=torch.float32
                )

                terminals = torch.tensor(
                    terminals, dtype=torch.float32
                )

                discounts = torch.tensor(
                    discounts, dtype=torch.float32
                )

                current_q = model(states).gather(
                    1, actions.unsqueeze(1)
                ).squeeze(1)

                with torch.no_grad():
                    best = model(next_states).argmax(1, keepdim=True)
                    next_q = target_model(next_states).gather(1, best).squeeze(1)

                    target_q = rewards + (
                        discounts * next_q * (1 - terminals)
                    )

                loss = loss_function(current_q, target_q)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
            if total_steps % 1000 == 0:
                target_model.load_state_dict(
                    model.state_dict()
                )

        results.append([
            episode + 1,
            total_reward,
            total_training_reward,
            steps,
            int(terminated),
            epsilon
        ])

        epsilon = max(
            epsilon_min,
            epsilon * epsilon_decay
        )

        print(
            f"Episode: {episode + 1}/{episodes} | "
            f"Reward: {total_reward:.2f} | "
            f"Steps: {steps} | "
            f"Success: {terminated} | "
            f"Epsilon: {epsilon:.3f}"
        )
        
    torch.save(model.state_dict(), model_path)

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Episode",
            "Reward",
            "Training Reward",
            "Steps",
            "Success",
            "Epsilon"
        ])

        writer.writerows(results)

    env.close()

    print(f"Training completed. Model saved to {model_path}")
    print(f"Results saved to {csv_path}")

    return model, results


if __name__ == "__main__":
    train()

