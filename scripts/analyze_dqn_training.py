
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = Path(
    "results/dqn_training/dqn_seed_42.json"
)

OUTPUT_DIR = Path("results/dqn_training/graphs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
episodes = data["episodes"]

episode_numbers = [e["episode_number"] for e in episodes]
rewards = [e["total_reward"] for e in episodes]
resources = [e["resources_collected"] for e in episodes]
losses = [e["average_loss"] for e in episodes]
epsilons = [e["epsilon"] for e in episodes]

def moving_average(values, window=10):
    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid",
    )

def save_plot(values, title, ylabel, filename):
    plt.figure(figsize=(11, 5))
    plt.plot(episode_numbers, values, alpha=0.35, label="Per episode")
    plt.plot(
        episode_numbers[9:],
        moving_average(values),
        linewidth=2,
        label="10-episode moving average",
    )
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close()

save_plot(
    rewards,
    "DQN Episode Reward",
    "Total reward",
    "episode_rewards.png",
)

save_plot(
    resources,
    "DQN Resource Collection",
    "Resources collected",
    "resource_collection.png",
)

save_plot(
    losses,
    "DQN Training Loss",
    "Average TD loss",
    "training_loss.png",
)

plt.figure(figsize=(11, 5))
plt.plot(episode_numbers, epsilons)
plt.title("DQN Exploration Decay")
plt.xlabel("Episode")
plt.ylabel("Epsilon")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "epsilon_decay.png", dpi=200)
plt.close()

print("Research graphs saved to:", OUTPUT_DIR)
for path in sorted(OUTPUT_DIR.glob("*.png")):
    print(path)
