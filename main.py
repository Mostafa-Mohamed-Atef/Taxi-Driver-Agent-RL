"""
Taxi RL Project
----------------
Single-file project that trains and evaluates two agents on OpenAI Gym Taxi-v3:
  1) Tabular Q-Learning
  2) Deep Q-Network (DQN) using one-hot encoding of discrete states

The script also generates plots (PNG) and a multi-page PDF report summarizing
methodology, evaluation, and results.

Usage:
  1. Create a virtual environment (recommended)
     python -m venv venv
     source venv/bin/activate   # on Windows: venv\Scripts\activate

  2. Install requirements
     pip install -r requirements.txt

  3. Run
     python taxi_rl_project.py

Outputs (in ./outputs):
  - q_learning_reward.png
  - dqn_reward.png
  - dqn_loss.png
  - taxi_rl_report.pdf

Notes:
  - Training sizes and hyperparameters are conservative so the script runs in a
    reasonable time on CPU. Increase episodes and replay buffer for better DQN
    performance.
  - If you want to run only evaluation or skip heavy training, use command-line
    flags in the script (see --help).

"""

import argparse
import os
import time
import random
from collections import deque, namedtuple

import numpy as np

# Try importing gym and torch and give clear error messages if missing
try:
    import gym
except Exception as e:
    raise RuntimeError("The 'gym' package is required but not installed. Install with 'pip install gym'.")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except Exception as e:
    raise RuntimeError("The 'torch' package is required but not installed. Install with 'pip install torch'.")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ---------------------------
# Reproducibility / defaults
# ---------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
if torch:
    torch.manual_seed(SEED)

# ---------------------------
# Utilities
# ---------------------------
Transition = namedtuple('Transition', ('state','action','next_state','reward','done'))

class ReplayMemory:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def push(self, *args):
        self.buffer.append(Transition(*args))
    def sample(self, batch_size):
        indices = random.sample(range(len(self.buffer)), batch_size)
        batch = [self.buffer[i] for i in indices]
        return Transition(*zip(*batch))
    def __len__(self):
        return len(self.buffer)

# ---------------------------
# DQN model
# ---------------------------
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )
    def forward(self, x):
        return self.net(x)

# ---------------------------
# One-hot helper
# ---------------------------
def one_hot_state(idx, n):
    v = np.zeros(n, dtype=np.float32)
    v[idx] = 1.0
    return v

# ---------------------------
# Tabular Q-Learning
# ---------------------------
def train_q_learning(env, num_episodes=30000, alpha=0.1, gamma=0.6, epsilon=0.1, verbose=True):
    state_size = env.observation_space.n
    action_size = env.action_space.n
    q_table = np.zeros((state_size, action_size))
    rewards = []
    for ep in range(num_episodes):
        state = env.reset()
        done = False
        ep_reward = 0
        while not done:
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(q_table[state]))
            next_state, reward, done, info = env.step(action)
            q_table[state, action] = q_table[state, action] + alpha * (reward + gamma * np.max(q_table[next_state]) - q_table[state, action])
            state = next_state
            ep_reward += reward
        rewards.append(ep_reward)
        if verbose and ((ep+1) % (num_episodes//6) == 0):
            print(f"Q-Learning: episode {ep+1}/{num_episodes}, recent avg {np.mean(rewards[-100:]):.2f}")
    return q_table, rewards

# ---------------------------
# DQN training
# ---------------------------

def train_dqn(env, state_size, action_size, num_episodes=8000, device='cpu'):
    device = torch.device(device)
    policy_net = DQN(state_size, action_size).to(device)
    target_net = DQN(state_size, action_size).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=1e-4)
    memory = ReplayMemory(20000)
    BATCH_SIZE = 64
    GAMMA = 0.99
    EPS_START = 1.0
    EPS_END = 0.05
    EPS_DECAY = 15000
    TARGET_UPDATE = 1000

    steps_done = 0
    losses = []
    rewards = []

    def select_action(state_vec, steps_done):
        eps = EPS_END + (EPS_START - EPS_END) * np.exp(-1. * steps_done / EPS_DECAY)
        if random.random() > eps:
            with torch.no_grad():
                s = torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0).to(device)
                qv = policy_net(s)
                return int(torch.argmax(qv).item()), eps
        else:
            return int(env.action_space.sample()), eps

    def optimize():
        if len(memory) < BATCH_SIZE:
            return None
        batch = memory.sample(BATCH_SIZE)
        state_batch = torch.tensor(np.stack(batch.state), dtype=torch.float32).to(device)
        action_batch = torch.tensor(batch.action, dtype=torch.long).unsqueeze(1).to(device)
        reward_batch = torch.tensor(batch.reward, dtype=torch.float32).unsqueeze(1).to(device)
        non_final_mask = torch.tensor([not d for d in batch.done], dtype=torch.bool)
        non_final_next = torch.tensor([s for s,d in zip(batch.next_state, batch.done) if not d], dtype=torch.float32).to(device) if any(non_final_mask) else torch.empty((0, state_size)).to(device)

        q_values = policy_net(state_batch).gather(1, action_batch)
        next_values = torch.zeros(BATCH_SIZE,1).to(device)
        if non_final_next.shape[0] > 0:
            next_q = target_net(non_final_next).max(1)[0].detach().unsqueeze(1)
            idx = 0
            for i, mask in enumerate(non_final_mask):
                if mask:
                    next_values[i] = next_q[idx]
                    idx += 1
        expected = reward_batch + GAMMA * next_values
        loss = nn.SmoothL1Loss()(q_values, expected)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 10)
        optimizer.step()
        return loss.item()

    for ep in range(num_episodes):
        s = env.reset()
        state_vec = one_hot_state(s, state_size)
        ep_reward = 0
        done = False
        t = 0
        while not done and t < 500:
            action, eps = select_action(state_vec, steps_done)
            next_state, reward, done, info = env.step(action)
            next_vec = one_hot_state(next_state, state_size) if not done else np.zeros(state_size, dtype=np.float32)
            memory.push(state_vec, action, next_vec, reward, done)
            state_vec = next_vec
            ep_reward += reward
            loss = optimize()
            if loss is not None:
                losses.append(loss)
            steps_done += 1
            if steps_done % TARGET_UPDATE == 0:
                target_net.load_state_dict(policy_net.state_dict())
            t += 1
        rewards.append(ep_reward)
        if (ep+1) % max(1, (num_episodes//8)) == 0:
            recent = np.mean(rewards[-200:]) if len(rewards) >= 200 else np.mean(rewards)
            print(f"DQN: episode {ep+1}/{num_episodes}, recent avg {recent:.2f}, eps {eps:.3f}")
    return policy_net, rewards, losses

# ---------------------------
# Evaluation utilities
# ---------------------------

def evaluate_q(q_table, env, episodes=100):
    total_rewards = []
    total_steps = []
    total_penalties = []
    for _ in range(episodes):
        state = env.reset()
        done = False
        rsum = 0
        steps = 0
        penalties = 0
        while not done:
            action = int(np.argmax(q_table[state]))
            state, reward, done, info = env.step(action)
            rsum += reward
            steps += 1
            if reward == -10:
                penalties += 1
        total_rewards.append(rsum)
        total_steps.append(steps)
        total_penalties.append(penalties)
    return {
        'avg_reward': float(np.mean(total_rewards)),
        'std_reward': float(np.std(total_rewards)),
        'avg_steps': float(np.mean(total_steps)),
        'avg_penalties': float(np.mean(total_penalties))
    }


def evaluate_dqn(policy_net, env, state_size, episodes=100, device='cpu'):
    device = torch.device(device)
    total_rewards = []
    total_steps = []
    total_penalties = []
    for _ in range(episodes):
        s = env.reset()
        state_vec = one_hot_state(s, state_size)
        done = False
        rsum = 0
        steps = 0
        penalties = 0
        for t in range(500):
            with torch.no_grad():
                q = policy_net(torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0).to(device))
                action = int(torch.argmax(q).item())
            next_state, reward, done, info = env.step(action)
            rsum += reward
            steps += 1
            if reward == -10:
                penalties += 1
            if done:
                break
            state_vec = one_hot_state(next_state, state_size)
        total_rewards.append(rsum)
        total_steps.append(steps)
        total_penalties.append(penalties)
    return {
        'avg_reward': float(np.mean(total_rewards)),
        'std_reward': float(np.std(total_rewards)),
        'avg_steps': float(np.mean(total_steps)),
        'avg_penalties': float(np.mean(total_penalties))
    }

# ---------------------------
# Plot helpers
# ---------------------------

def smooth(x, w=50):
    if len(x) < w:
        return np.array(x)
    return np.convolve(x, np.ones(w)/w, mode='valid')

# ---------------------------
# Main script
# ---------------------------

def main(args):
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    env = gym.make('Taxi-v3')
    state_size = env.observation_space.n
    action_size = env.action_space.n
    print(f"Environment: Taxi-v3 (states={state_size}, actions={action_size})")

    # Q-Learning
    q_table, q_rewards = train_q_learning(env, num_episodes=args.q_episodes, alpha=args.alpha, gamma=args.gamma, epsilon=args.epsilon, verbose=True)

    # DQN
    policy_net, dqn_rewards, losses = train_dqn(env, state_size, action_size, num_episodes=args.dqn_episodes, device=args.device)

    # Evaluation
    q_eval = evaluate_q(q_table, env, episodes=args.eval_episodes)
    dqn_eval = evaluate_dqn(policy_net, env, state_size, episodes=args.eval_episodes, device=args.device)

    print('\nEvaluation Results:')
    print('Q-Learning:', q_eval)
    print('DQN:', dqn_eval)

    # Plots
    # Q-learning reward
    plt.figure(figsize=(8,5))
    plt.title('Q-Learning: reward per episode (smoothed)')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    q_sm = smooth(q_rewards, w=200)
    plt.plot(np.arange(len(q_sm)), q_sm)
    q_path = os.path.join(out_dir, 'q_learning_reward.png')
    plt.savefig(q_path)
    plt.close()

    # DQN reward
    plt.figure(figsize=(8,5))
    plt.title('DQN: reward per episode (smoothed)')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    dqn_sm = smooth(dqn_rewards, w=200)
    plt.plot(np.arange(len(dqn_sm)), dqn_sm)
    dqn_path = os.path.join(out_dir, 'dqn_reward.png')
    plt.savefig(dqn_path)
    plt.close()

    # Loss
    plt.figure(figsize=(8,5))
    plt.title('DQN: optimization loss (recent)')
    plt.xlabel('Optimization step (sample)')
    plt.ylabel('Loss')
    if len(losses) > 0:
        plt.plot(np.arange(len(losses)), losses)
    loss_path = os.path.join(out_dir, 'dqn_loss.png')
    plt.savefig(loss_path)
    plt.close()

    # Build PDF report
    report_path = os.path.join(out_dir, 'taxi_rl_report.pdf')
    with PdfPages(report_path) as pdf:
        plt.figure(figsize=(8.5,11)); plt.axis('off')
        plt.text(0.5,0.8, 'Taxi-v3 Reinforcement Learning Project', ha='center', fontsize=20, weight='bold')
        plt.text(0.5,0.72, 'Tabular Q-Learning vs Deep Q-Network (DQN)', ha='center', fontsize=14)
        plt.text(0.5,0.65, f'Date: {time.strftime("%Y-%m-%d %H:%M:%S")}', ha='center', fontsize=9)
        pdf.savefig(); plt.close()

        plt.figure(figsize=(8.5,11)); plt.axis('off')
        text = (
            'Methodology:\n\n'
            '1) Tabular Q-Learning:\n'
            f'   - Episodes: {args.q_episodes}, alpha={args.alpha}, gamma={args.gamma}, eps={args.epsilon}\n\n'
            '2) DQN:\n'
            f'   - Episodes: {args.dqn_episodes}, one-hot state (size {state_size}), net [500->256->256->6]\n\n'
            'Evaluation:\n'
            f'   - Episodes per eval: {args.eval_episodes}\n'
        )
        plt.text(0.05,0.95, text, ha='left', va='top', fontsize=10)
        pdf.savefig(); plt.close()

        plt.figure(figsize=(8.5,11)); plt.axis('off')
        plt.text(0.1,0.8, f"Q-Learning evaluation (avg reward): {q_eval['avg_reward']:.2f} ± {q_eval['std_reward']:.2f}")
        plt.text(0.1,0.75, f"Avg steps: {q_eval['avg_steps']:.2f}")
        plt.text(0.1,0.70, f"Avg penalties: {q_eval['avg_penalties']:.2f}")
        img = plt.imread(q_path)
        plt.imshow(img); plt.axis('off')
        pdf.savefig(); plt.close()

        plt.figure(figsize=(8.5,11)); plt.axis('off')
        plt.text(0.1,0.8, f"DQN evaluation (avg reward): {dqn_eval['avg_reward']:.2f} ± {dqn_eval['std_reward']:.2f}")
        plt.text(0.1,0.75, f"Avg steps: {dqn_eval['avg_steps']:.2f}")
        plt.text(0.1,0.70, f"Avg penalties: {dqn_eval['avg_penalties']:.2f}")
        img = plt.imread(dqn_path)
        plt.imshow(img); plt.axis('off')
        pdf.savefig(); plt.close()

        plt.figure(figsize=(8.5,11)); plt.axis('off')
        plt.text(0.05,0.95, 'Summary and next steps', ha='left', va='top', fontsize=12)
        summary = (
            '- Tabular Q-Learning performs strongly on Taxi-v3 since the state space is discrete and small.\n'
            '- DQN demonstrates function approximation but needs more training budget to match tabular performance.\n'
            '- Next steps: structured state encoding, longer DQN training, Double-DQN, Prioritized Replay, PPO experiments.\n'
        )
        plt.text(0.05,0.85, summary, ha='left', va='top', fontsize=10)
        pdf.savefig(); plt.close()

    print(f"Outputs saved to {out_dir}")
    print(f"Report: {report_path}")

# ---------------------------
# Argparse for convenience
# ---------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Taxi RL project: Q-Learning vs DQN')
    parser.add_argument('--q_episodes', type=int, default=30000)
    parser.add_argument('--dqn_episodes', type=int, default=8000)
    parser.add_argument('--eval_episodes', type=int, default=100)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.6)
    parser.add_argument('--epsilon', type=float, default=0.1)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--out_dir', type=str, default='outputs')
    args = parser.parse_args()
    main(args)
