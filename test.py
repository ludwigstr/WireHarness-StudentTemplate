"""
WireHarnessRouting-v0 — Student Starter Template
=================================================
This is the entry point for implementing and testing your own RL algorithm
on the Multi-Agent Wire Harness Routing environment.

Installation:
    git clone https://github.com/ludwigstr/WireHarness-MultiAgent-RL.git
    pip install -e WireHarness-MultiAgent-RL

Environment overview:
    - 5 AGV movers on a 3.5 x 3.5 m table carrying cable segments
    - Goal: navigate all movers to a target configuration
    - Episode ends when all movers reach their target (success) or
      after max_episode_steps (truncation)

Observation space: Box(31,) float32
    [0:20]  Pairwise distances (x, y) between all 10 mover pairs
    [20:30] Distance and angle to target for each of the 5 movers
    [30]    Target configuration index (0-4)

Action space: Box(10,) float32 in [-1, 1]
    Normalised (vx, vy) velocity for each of the 5 movers
"""

import os
import sys
import warnings

# Set rendering backend before any MuJoCo import.
# 'egl' is Linux-only; use 'glfw' on Windows or 'osmesa' for headless servers.
if sys.platform == "win32":
    os.environ.setdefault("MUJOCO_GL", "glfw")

import numpy as np
import gymnasium as gym
import wireharness_gym  # registers WireHarnessRouting-v0 and -v1

# ── Environment setup ──────────────────────────────────────────────────────
env = gym.make(
    "WireHarnessRouting-v0",   # fixed target config 0
    # "WireHarnessRouting-v1", # random target config each episode
    max_episode_steps=750,
)

print("Observation space:", env.observation_space)  # Box(31,) float32
print("Action space     :", env.action_space)        # Box(10,) float32 in [-1, 1]

# ── Training / evaluation loop ─────────────────────────────────────────────
NUM_EPISODES = 3

for episode in range(NUM_EPISODES):
    obs, info = env.reset(seed=episode)
    total_reward = 0.0

    while True:
        # ----------------------------------------------------------------
        # TODO: Replace env.action_space.sample() with your own policy.
        #       Input:  obs  — numpy array of shape (31,)
        #       Output: action — numpy array of shape (10,) in [-1, 1]
        # ----------------------------------------------------------------
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if terminated or truncated:
            result = "SUCCESS" if info.get("all_reached") else "timeout"
            print(f"Episode {episode + 1}: {result}  |  total reward: {total_reward:.1f}")
            break

env.close()
