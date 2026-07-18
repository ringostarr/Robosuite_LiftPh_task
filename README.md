# Residual Offline RL on Lift-PH

Behavior Cloning baseline vs. three residual offline-RL corrections — **AWAC**, **IQL**, and **TD3+BC** — on the [robomimic](https://robomimic.github.io/) `lift-ph` (proficient-human) task, simulated in [robosuite](https://robosuite.ai/) / MuJoCo.

Each residual policy wraps a **frozen BC policy** with a small bounded correction head (`a = clip(a_bc + δ, -1, 1)`), then learns `δ` with one of the three offline-RL objectives. A single run trains everything and prints one side-by-side comparison table.

## What it does

1. Trains a BC policy on the demonstrations (baseline).
2. Trains a residual correction with each of AWAC, IQL, and TD3+BC.
3. Evaluates all four policies in the live environment (BC raw; residuals behind a demo-range safety shield).
4. Prints a comparison table: success rate, mean steps on success, p99 action latency, Δ-success vs. BC, and parameter counts.

## Requirements

```bash
pip install robomimic==0.3.0 robosuite==1.4.1 torch h5py imageio imageio-ffmpeg tqdm
```

The script pins these versions and includes a runtime patch to `robosuite`'s `base_controller.py` for compatibility with **mujoco >= 3** (the `mj_fullM` signature and mass-matrix allocation changed).

## Running it

> **Important (Colab / fresh kernel):** install the packages first, then **restart the runtime** *before* running the patch, because the controller C-extension can get imported and cached in a half-patched state. After a restart you do not need to reinstall — the packages persist for the session.

```
1. Run the pip install
2. Restart the runtime
3. Run compare_methods.py from the top
```

The `lift-ph` low-dim dataset (~22 MB) downloads automatically on first run and is cached.

Runs on CPU by default (the networks are tiny). Set `DEVICE = "cuda"` if you have a GPU.

## Configuration

| Variable        | Default             | Meaning                                        |
|-----------------|---------------------|------------------------------------------------|
| `DEVICE`        | `"cpu"`             | `"cuda"` to use a GPU                           |
| `BC_EPOCHS`     | `20`                | BC training epochs                             |
| `TRAIN_STEPS`   | `10000`             | gradient steps per residual method             |
| `METHODS`       | `["awac","iql","td3bc"]` | which residual variants to train/compare  |
| `N_ROLL`        | `30`                | rollouts per method for the main table         |
| `RUN_MULTISEED` | `False`             | flip on for a mean ± std robustness table (slow) |

## Outputs

- Console: the final comparison table + a headline "BEST" line.
- `bc.pt`, `residual_awac.pt`, `residual_iql.pt`, `residual_td3bc.pt` — saved weights.
- `rollout_bc.mp4`, `rollout_awac.mp4`, ... — a video of one successful rollout per method.

(Paths default to `/content/` for Colab; change them if running locally.)

## Method notes

- **AWAC** — TD critic with target policy + smoothing noise; advantage-weighted regression of the residual toward `(a_data − a_bc)`.
- **IQL** — expectile value network `V(s)`; the critic bootstraps `V(s')` so it never queries out-of-distribution actions; advantage-weighted actor with `A = Q(s,a) − V(s)`.
- **TD3+BC** — TD critic (as AWAC); deterministic policy gradient with per-batch-normalized Q plus a BC anchor term.

All three keep the BC backbone frozen and penalize residual magnitude, so corrections stay small and close to the demonstrated behavior.
