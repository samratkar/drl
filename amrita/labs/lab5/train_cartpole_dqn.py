"""
Lab Assignment 5: Deep Q-Network (DQN) for CartPole Balancing Benchmark.
References and utilizes the modular RL architecture from ../code/rl_base.py.

This script:
1. Formulates CartPole-v1 as a Markov Decision Process (MDP).
2. Initializes the DQNAgent (Experience Replay, Target Network, Epsilon-greedy decay).
3. Trains the agent across episodes, recording rewards, moving averages, and losses.
4. Generates and saves high-resolution learning curves (cartpole_learning_curve.png).
5. Saves the trained model checkpoint (dqn_cartpole_model.pt).
6. Evaluates the policy deterministically across 10 evaluation trials to report the final success rate.
"""

import sys
import os
import random
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script rendering
import matplotlib.pyplot as plt

# Self-contained import from local lab5 module
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from .rl_core import DQNAgent, ReplayBuffer, QNetwork
except ImportError:
    from rl_core import DQNAgent, ReplayBuffer, QNetwork

try:
    import gymnasium as gym
except ImportError:
    import gym

def train_cartpole(
    num_episodes: int = 350,
    max_steps_per_episode: int = 500,
    target_avg_reward: float = 195.0,
    seed: int = 42
):
    print("=" * 75)
    print("LAB 5: REINFORCEMENT LEARNING EXPLORATION - DQN CARTPOLE BALANCING")
    print("Referencing Modular RL Foundation from ../code/rl_base.py")
    print("=" * 75)

    # Set random seeds for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Initialize environment
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]  # 4: [cart_pos, cart_vel, pole_angle, pole_ang_vel]
    action_dim = env.action_space.n             # 2: [0: push left, 1: push right]

    print(f"[*] Environment: CartPole-v1")
    print(f"[*] State Space Dimension: {state_dim}")
    print(f"[*] Action Space Dimension: {action_dim}")

    # Instantiate DQN Agent from modular rl_base
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        buffer_capacity=20000,
        batch_size=64,
        target_update_freq=10,
        device="cpu"
    )

    episode_rewards = []
    moving_avg_rewards = []
    losses = []
    epsilons = []
    milestone_logs = []

    solved_episode = None

    for episode in range(1, num_episodes + 1):
        state, info = env.reset(seed=seed + episode)
        episode_reward = 0.0
        episode_loss = []

        for step in range(max_steps_per_episode):
            action = agent.select_action(state, evaluate=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store transition in replay buffer
            agent.memory.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward

            # Update Q-network
            loss = agent.update()
            if loss is not None:
                episode_loss.append(loss)

            if done:
                break

        # Decay exploration rate
        agent.update_epsilon()

        # Update target network periodically
        if episode % agent.target_update_freq == 0:
            agent.update_target_network()

        # Track metrics
        episode_rewards.append(episode_reward)
        avg_reward_100 = float(np.mean(episode_rewards[-100:]))
        moving_avg_rewards.append(avg_reward_100)
        mean_loss = float(np.mean(episode_loss)) if episode_loss else 0.0
        losses.append(mean_loss)
        epsilons.append(agent.epsilon)

        if episode % 25 == 0 or episode == 1:
            log_entry = {
                "episode": episode,
                "reward": float(episode_reward),
                "moving_avg_100": round(avg_reward_100, 2),
                "epsilon": round(agent.epsilon, 4),
                "loss": round(mean_loss, 4)
            }
            milestone_logs.append(log_entry)
            print(f"[Episode {episode:03d}/{num_episodes}] Reward: {episode_reward:5.1f} | "
                  f"100-Ep Avg: {avg_reward_100:6.2f} | Epsilon: {agent.epsilon:.4f} | Loss: {mean_loss:.4f}")

        # Check if environment solved criterion is met
        if solved_episode is None and avg_reward_100 >= target_avg_reward and len(episode_rewards) >= 100:
            solved_episode = episode
            print(f"\n>>> [CRITERIA MET] Environment Solved at Episode {episode}! (100-Ep Avg = {avg_reward_100:.2f}) <<<\n")

    env.close()

    # Final deterministic evaluation (10 runs)
    print("\n--- Final Policy Deterministic Evaluation (Greedy Policy, 10 Trials) ---")
    eval_env = gym.make("CartPole-v1")
    eval_rewards = []
    for t in range(10):
        s, _ = eval_env.reset(seed=1000 + t)
        tot_r = 0.0
        for _ in range(max_steps_per_episode):
            a = agent.select_action(s, evaluate=True)
            s, r, term, trunc, _ = eval_env.step(a)
            tot_r += r
            if term or trunc:
                break
        eval_rewards.append(tot_r)
    eval_env.close()

    final_eval_avg = float(np.mean(eval_rewards))
    success_rate = float(sum(1 for r in eval_rewards if r >= target_avg_reward) / len(eval_rewards)) * 100.0

    print(f"Evaluation Rewards (10 runs): {eval_rewards}")
    print(f"Mean Evaluation Reward:       {final_eval_avg:.2f}")
    print(f"Task Success Rate:            {success_rate:.1f}%")

    # Save Model Weights
    model_save_path = os.path.join(current_dir, "dqn_cartpole_model.pt")
    torch.save(agent.q_net.state_dict(), model_save_path)
    print(f"[*] Trained Q-Network saved to: {model_save_path}")

    # Generate Learning Curve Plot
    plot_path = os.path.join(current_dir, "cartpole_learning_curve.png")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Plot 1: Reward vs Episodes
    ax1.plot(range(1, num_episodes + 1), episode_rewards, alpha=0.35, color="dodgerblue", label="Episode Reward")
    ax1.plot(range(1, num_episodes + 1), moving_avg_rewards, color="crimson", linewidth=2.5, label="100-Episode Moving Average")
    ax1.axhline(y=target_avg_reward, color="forestgreen", linestyle="--", linewidth=1.5, label=f"Solved Benchmark ({target_avg_reward})")
    if solved_episode:
        ax1.axvline(x=solved_episode, color="gold", linestyle=":", linewidth=2, label=f"Solved at Ep {solved_episode}")
    ax1.set_ylabel("Total Reward per Episode", fontsize=11, fontweight="bold")
    ax1.set_title("CartPole-v1: Deep Q-Network (DQN) Learning Curve & Policy Convergence", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Plot 2: Epsilon Decay & Loss
    ax2.plot(range(1, num_episodes + 1), epsilons, color="darkorange", linewidth=2, label="Epsilon (Exploration Rate)")
    ax2.set_xlabel("Training Episodes", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Epsilon Value", fontsize=11, fontweight="bold", color="darkorange")
    ax2.tick_params(axis="y", labelcolor="darkorange")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.5)

    ax2_loss = ax2.twinx()
    ax2_loss.plot(range(1, num_episodes + 1), losses, color="purple", alpha=0.4, label="Bellman Huber Loss")
    ax2_loss.set_ylabel("TD Loss", fontsize=11, fontweight="bold", color="purple")
    ax2_loss.tick_params(axis="y", labelcolor="purple")

    fig.tight_layout()
    plt.savefig(plot_path, dpi=300)
    svg_plot_path = os.path.join(current_dir, "cartpole_learning_curve.svg")
    plt.savefig(svg_plot_path, format="svg")
    plt.close()
    print(f"[*] Learning curve chart saved to: {plot_path} and {svg_plot_path}")

    # Output experiment data summary to JSON for reporting
    summary = {
        "application": "CartPole Balancing (CartPole-v1)",
        "algorithm": "Deep Q-Network (DQN)",
        "total_episodes": num_episodes,
        "solved_episode": solved_episode,
        "target_threshold": target_avg_reward,
        "final_100_avg_reward": round(moving_avg_rewards[-1], 2),
        "evaluation_trials": eval_rewards,
        "mean_evaluation_reward": round(final_eval_avg, 2),
        "success_rate_percent": success_rate,
        "milestones": milestone_logs
    }
    summary_path = os.path.join(current_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[*] Training metrics summary saved to: {summary_path}")

if __name__ == "__main__":
    train_cartpole(num_episodes=300)
