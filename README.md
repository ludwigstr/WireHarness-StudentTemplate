# WireHarness Gym — Student Starter

Starting point for testing your own RL algorithm on the **Multi-Agent Wire Harness Routing** environment.

## Installation

```bash
git clone https://github.com/ludwigstr/WireHarness-MultiAgent-RL.git
pip install -e WireHarness-MultiAgent-RL
```

> **Note:** `pip install git+...` does **not** work — an editable local install is required because the MuJoCo simulation files are not bundled in the wheel.

## Files

| File | Purpose |
|---|---|
| `test.py` | Minimal starter — replace the random policy with your own |
| `test_random.py` | Full test with video recording, CLI arguments, and episode stats |

## Quick start

```python
import gymnasium as gym
import wireharness_gym

env = gym.make("WireHarnessRouting-v0", max_episode_steps=750)
obs, info = env.reset(seed=0)

obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Environment

| | |
|---|---|
| **Observation space** | `Box(31,)` float32 |
| **Action space** | `Box(10,)` float32 in `[-1, 1]` |
| **Max steps** | 750 |
| **Reward** | −1/step, −collision penalty, +25 on success |

`WireHarnessRouting-v0` — fixed target configuration 0  
`WireHarnessRouting-v1` — random target configuration each episode

## Running the full test with video

```bash
python test_random.py                        # 750 steps, config 0
python test_random.py --steps 300 --cfg 2    # 300 steps, config 2
python test_random.py --no-video             # no video output
```
