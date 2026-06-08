"""
WireHarnessRouting - Full test with random actions and video recording
======================================================================
Runs the environment for MAX_STEPS steps with random actions and
optionally records the rollout as an MP4.

Requirements:
    git clone https://github.com/ludwigstr/WireHarness-MultiAgent-RL.git
    pip install -e WireHarness-MultiAgent-RL

Usage:
    python test_random.py
    python test_random.py --steps 300 --cfg 2 --seed 7 --no-video
"""

import os
import sys
import argparse
import warnings

# Must be set before any MuJoCo import.
# 'egl' is Linux-only; use 'glfw' on Windows Desktop.
if sys.platform == "win32":
    os.environ.setdefault("MUJOCO_GL", "glfw")

# Video is saved relative to the script directory, independent of cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))

# ── Arguments ──────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="WireHarness random-rollout test")
parser.add_argument("--steps",    type=int,  default=750,  help="Number of steps (default: 750)")
parser.add_argument("--cfg",      type=int,  default=0,    help="Target config 0-4 (default: 0)")
parser.add_argument("--seed",     type=int,  default=0,    help="RNG seed (default: 0)")
parser.add_argument("--no-video", action="store_true",     help="Disable video recording")
parser.add_argument("--fps",      type=int,  default=30,   help="Video FPS (default: 30)")
parser.add_argument("--out",      type=str,  default=os.path.join(_HERE, "random_rollout.mp4"),
                    help="Output path for the video")
args = parser.parse_args()

# ── 1. Import & Registration ───────────────────────────────────────────────
print("=" * 60)
print("1/4  Import & Registration")
print("=" * 60)

try:
    import numpy as np
    import gymnasium as gym
    import wireharness_gym
except ImportError as e:
    sys.exit(
        f"\n[ERROR] {e}\n\n"
        "Please install the environment first:\n"
        "    git clone https://github.com/ludwigstr/WireHarness-MultiAgent-RL.git\n"
        "    pip install -e WireHarness-MultiAgent-RL\n"
    )

registered = [k for k in gym.envs.registry if "WireHarness" in k]
print(f"  Registered envs: {registered}")
assert registered, "No WireHarness environments registered"

# ── 2. Create env & check spaces ───────────────────────────────────────────
print("\n" + "=" * 60)
print("2/4  Spaces")
print("=" * 60)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = gym.make(
        "WireHarnessRouting-v0",
        render_mode="rgb_array",
        target_config_idx=args.cfg,
        max_episode_steps=args.steps,
    )

print(f"  observation_space : {env.observation_space}")
print(f"  action_space      : {env.action_space}")
assert env.observation_space.shape == (31,)
assert env.action_space.shape      == (10,)

# ── 3. Reset ───────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("3/4  reset()")
print("=" * 60)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    obs, info = env.reset(seed=args.seed)

obs = obs.astype(np.float32)
print(f"  obs shape  : {obs.shape}  dtype: {obs.dtype}")
print(f"  obs[:5]    : {np.round(obs[:5], 4)}")
print(f"  target_cfg : {info['target_config_idx']}")
assert np.all(np.isfinite(obs)), "NaN/Inf in initial observation"

# ── 4. Rollout with random actions + video ─────────────────────────────────
print("\n" + "=" * 60)
print(f"4/4  Rollout ({args.steps} steps, cfg={args.cfg}, seed={args.seed})")
print("=" * 60)

inner = env.unwrapped._env
record = not args.no_video

if record:
    inner.start_video(args.out, fps=args.fps)
    print(f"  Recording -> {args.out}")

total_reward   = 0.0
episode_resets = 0
log_interval   = args.steps // 5

for step in range(1, args.steps + 1):
    action = env.action_space.sample()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obs, reward, terminated, truncated, info = env.step(action)

    obs = obs.astype(np.float32)
    total_reward += reward

    if record:
        inner.capture_frame()

    if step % log_interval == 0 or terminated or truncated:
        dists = [f"{d:.3f}" for d in info["mover_distances"]]
        print(f"  step {step:>4}  r={reward:+.2f}  cum={total_reward:+.1f}"
              f"  dists=[{', '.join(dists)}]  done={terminated}")

    if terminated or truncated:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obs, info = env.reset()
        obs = obs.astype(np.float32)
        episode_resets += 1

print(f"\n  {args.steps} steps completed  |  {episode_resets} episode reset(s)")
print(f"  Total reward: {total_reward:.1f}")

if record:
    inner.finish_video()
    if os.path.exists(args.out):
        size_kb = os.path.getsize(args.out) // 1024
        print(f"  Video: {args.out}  ({size_kb} KB, {inner._frame_count} frames)")
    else:
        print("  [ERROR] Video was not created")

env.close()

print("\n" + "=" * 60)
print("ALL TESTS PASSED")
print("=" * 60)
