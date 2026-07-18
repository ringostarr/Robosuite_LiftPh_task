# ============================================================
#  Lift-PH: BC baseline vs. residual offline-RL corrections
#  Methods compared:  BC  |  AWAC  |  IQL  |  TD3+BC
#  This is the notebook script converted so a SINGLE run trains
#  all residual variants and prints one side-by-side comparison.
# ============================================================

# ---- cell 0: install (Colab/Jupyter) --------------------------------------
# !pip install -q robomimic==0.3.0 robosuite==1.4.1 torch h5py imageio imageio-ffmpeg tqdm
# print("Installed.")

# ---- cell 1: patch robosuite for mujoco>=3 --------------------------------
import importlib.util, os, sys

spec = importlib.util.find_spec("robosuite")
_bc  = os.path.join(os.path.dirname(spec.origin), "controllers", "base_controller.py")
src  = open(_bc).read()

src = src.replace(
    "mujoco.mj_fullM(self.sim.model._model, mass_matrix, self.sim.data.qM)",
    "mujoco.mj_fullM(self.sim.model._model, self.sim.data._data, mass_matrix)")

flat  = 'np.ndarray(shape=(len(self.sim.data.qvel) ** 2,), dtype=np.float64, order="C")'
two_d = 'np.ndarray(shape=(len(self.sim.data.qvel), len(self.sim.data.qvel)), dtype=np.float64, order="C")'
if flat in src:
    src = src.replace(flat, two_d)

open(_bc, "w").write(src)
chk = open(_bc).read()
print("call patched :", "self.sim.data._data, mass_matrix" in chk)
print("alloc 2-D ok :", "** 2,)" not in chk)

# EGL rendering MUST be set before importing mujoco/robosuite.
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"

import torch
import numpy as np

DEVICE = "cpu"   # set to "cuda" if you have a GPU

# ---- download lift-ph low-dim dataset -------------------------------------
import glob, subprocess, robomimic
_GLOB = os.path.join(os.path.dirname(robomimic.__file__), "..",
                     "datasets", "lift", "ph", "low_dim*.hdf5")
if not glob.glob(_GLOB):
    print("Downloading lift-ph dataset...")
    subprocess.run(
        ["python", "-m", "robomimic.scripts.download_datasets",
         "--tasks", "lift", "--dataset_types", "ph", "--hdf5_types", "low_dim"],
        check=True,
    )
DATASET_PATH = sorted(glob.glob(_GLOB))[0]
print(f"Dataset: {DATASET_PATH}")

# ---- dataset ---------------------------------------------------------------
import h5py
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

OBS_KEYS = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
OBS_DIM = 19
ACT_DIM = 7


def _flatten_obs_batch(obs_group):
    return np.concatenate([obs_group[k][:] for k in OBS_KEYS], axis=-1).astype(np.float32)


class LiftPHDataset(Dataset):
    """Loads the entire dataset into RAM once (~2 MB for lift-ph)."""
    def __init__(self, hdf5_path):
        with h5py.File(hdf5_path, "r") as f:
            o, a, r, no, d = [], [], [], [], []
            for k in sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1])):
                demo = f["data"][k]
                o.append(_flatten_obs_batch(demo["obs"]))
                a.append(demo["actions"][:].astype(np.float32))
                r.append(demo["rewards"][:].astype(np.float32))
                no.append(_flatten_obs_batch(demo["next_obs"]))
                d.append(demo["dones"][:].astype(np.float32))
        self.obs      = torch.from_numpy(np.concatenate(o,  axis=0))
        self.actions  = torch.from_numpy(np.concatenate(a,  axis=0))
        self.rewards  = torch.from_numpy(np.concatenate(r,  axis=0))
        self.next_obs = torch.from_numpy(np.concatenate(no, axis=0))
        self.dones    = torch.from_numpy(np.concatenate(d,  axis=0))

    def __len__(self):
        return self.obs.shape[0]

    def __getitem__(self, idx):
        return {
            "obs":      self.obs[idx],
            "action":   self.actions[idx],
            "reward":   self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "done":     self.dones[idx],
        }


_full = LiftPHDataset(DATASET_PATH)
OBS_MEAN = _full.obs.mean(dim=0)
OBS_STD  = _full.obs.std(dim=0) + 1e-6
assert OBS_MEAN.shape[0] == OBS_DIM
print(f"Dataset: {len(_full)} transitions (cached in RAM)")


# ============================================================
#  Models
# ============================================================
class BCPolicy(nn.Module):
    """3-layer MLP BC policy with obs normalization + tanh output."""
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
            nn.Linear(hidden, act_dim), nn.Tanh(),
        )
        self.register_buffer("obs_mean", OBS_MEAN.clone())
        self.register_buffer("obs_std",  OBS_STD.clone())

    def forward(self, obs):
        return self.net((obs - self.obs_mean) / self.obs_std)

    @torch.no_grad()
    def act(self, obs):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        return self.forward(obs).squeeze(0)


class ResidualPolicy(nn.Module):
    """Frozen BC + small bounded correction head."""
    def __init__(self, bc_policy, act_dim=ACT_DIM, delta_bound=0.05, hidden=128):
        super().__init__()
        self.bc = bc_policy
        for p in self.bc.parameters():
            p.requires_grad_(False)
        self.bc.eval()
        self.delta_bound = delta_bound
        self.delta_net = nn.Sequential(
            nn.Linear(OBS_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )
        nn.init.zeros_(self.delta_net[-1].weight)   # start identical to BC
        nn.init.zeros_(self.delta_net[-1].bias)
        self.register_buffer("obs_mean", bc_policy.obs_mean.clone())
        self.register_buffer("obs_std",  bc_policy.obs_std.clone())

    def _norm(self, obs):
        return (obs - self.obs_mean) / self.obs_std

    def raw_delta(self, obs):
        return self.delta_net(self._norm(obs))

    def forward(self, obs):
        with torch.no_grad():
            a_bc = self.bc(obs).detach()
        delta = self.delta_bound * torch.tanh(self.raw_delta(obs))
        return torch.clamp(a_bc + delta, -1.0, 1.0)

    @torch.no_grad()
    def act(self, obs):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        return self.forward(obs).squeeze(0)


class QCritic(nn.Module):
    """Twin Q(s, a)."""
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=256):
        super().__init__()
        def mlp():
            return nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, 1),
            )
        self.q1, self.q2 = mlp(), mlp()

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_only(self, obs, act):
        return self.q1(torch.cat([obs, act], dim=-1))

    def q2_only(self, obs, act):
        return self.q2(torch.cat([obs, act], dim=-1))


class ValueNet(nn.Module):
    """V(s) for IQL — expectile regression on Q(s, a_data)."""
    def __init__(self, obs_dim=OBS_DIM, hidden=256):
        super().__init__()
        self.v = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs):
        return self.v(obs)


def expectile_loss(diff, tau):
    w = torch.where(diff > 0, tau, 1.0 - tau)
    return (w * diff.pow(2)).mean()


# ============================================================
#  Behavior Cloning (baseline)
# ============================================================
from tqdm.auto import tqdm

BC_EPOCHS = 20
BC_LR     = 1e-3
BC_BS     = 256

torch.manual_seed(42); np.random.seed(42)
bc_policy = BCPolicy().to(DEVICE)

bc_loader = DataLoader(LiftPHDataset(DATASET_PATH), batch_size=BC_BS,
                       shuffle=True, num_workers=0, drop_last=True)
bc_opt = torch.optim.Adam(bc_policy.parameters(), lr=BC_LR)

bc_policy.train()
for epoch in range(BC_EPOCHS):
    epoch_loss, n_batches = 0.0, 0
    for batch in bc_loader:
        obs    = batch["obs"].to(DEVICE)
        action = batch["action"].to(DEVICE)
        pred   = bc_policy(obs)
        loss   = F.mse_loss(pred, action)
        bc_opt.zero_grad(); loss.backward(); bc_opt.step()
        epoch_loss += loss.item(); n_batches += 1
    if epoch % 3 == 0 or epoch == BC_EPOCHS - 1:
        print(f"epoch {epoch:2d}  bc_mse {epoch_loss / n_batches:.6f}")

bc_policy.eval()
for p in bc_policy.parameters():
    p.requires_grad_(False)
torch.save(bc_policy.state_dict(), "/content/bc.pt")
print("BC trained and frozen.")


# ============================================================
#  Environment + evaluation harness
# ============================================================
import time, imageio


def make_env():
    import robosuite
    from robosuite.controllers import load_controller_config
    return robosuite.make(
        env_name="Lift", robots="Panda",
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        has_renderer=False, has_offscreen_renderer=True,
        use_camera_obs=False, reward_shaping=False,
        horizon=400, ignore_done=False, camera_names="agentview",
    )


def flatten_obs_dict(obs_dict):
    if "object" not in obs_dict and "object-state" in obs_dict:
        obs_dict = {**obs_dict, "object": obs_dict["object-state"]}
    return np.concatenate([obs_dict[k] for k in OBS_KEYS], axis=-1).astype(np.float32)


def run_rollout(env, policy, shield=None, max_steps=400, render=False):
    obs = flatten_obs_dict(env.reset())
    prev_action = None
    success = False
    latencies, frames = [], []
    for t in range(max_steps):
        obs_t = torch.from_numpy(obs).float().to(DEVICE)
        t0 = time.perf_counter()
        with torch.no_grad():
            action = policy.act(obs_t).cpu().numpy()
        latencies.append((time.perf_counter() - t0) * 1000)
        if shield is not None:
            action = shield(action, prev_action)
        prev_action = action
        next_obs_dict, reward, done, info = env.step(action)
        obs = flatten_obs_dict(next_obs_dict)
        if render:
            frames.append(np.flipud(env.sim.render(height=256, width=256, camera_name="agentview")))
        if env._check_success():
            success = True
            break
        if done:
            break
    return success, t + 1, latencies, frames


def evaluate(policy, shield=None, n_rollouts=30, seed=42, save_video=None, label=""):
    np.random.seed(seed); torch.manual_seed(seed)
    env = make_env()
    successes, steps_list, all_lat = [], [], []
    saved = False
    pbar = tqdm(range(n_rollouts), desc=f"eval {label}")
    for i in pbar:
        render = save_video is not None and not saved
        ok, steps, lat, frames = run_rollout(env, policy, shield=shield, render=render)
        successes.append(ok); steps_list.append(steps); all_lat.extend(lat)
        if render and ok and save_video:
            imageio.mimsave(save_video, frames, fps=20); saved = True
        pbar.set_postfix(success_rate=f"{np.mean(successes):.2f}")
    sr = float(np.mean(successes))
    ok_steps = [s for s, o in zip(steps_list, successes) if o]
    return {
        "success_rate":          sr,
        "n":                     n_rollouts,
        "mean_steps_on_success": float(np.mean(ok_steps)) if ok_steps else 0.0,
        "p99_latency_ms":        float(np.percentile(all_lat, 99)),
    }


# ============================================================
#  Safety shield (clip to demo action range + margin)
# ============================================================
class SafetyShield:
    def __init__(self, act_low, act_high):
        self.low  = np.asarray(act_low,  dtype=np.float32)
        self.high = np.asarray(act_high, dtype=np.float32)

    def __call__(self, action, prev_action=None):
        return np.clip(np.asarray(action, dtype=np.float32), self.low, self.high)


demo_A    = _full.actions.numpy()
MARGIN    = 0.10
data_low  = demo_A.min(axis=0)
data_high = demo_A.max(axis=0)
act_low   = np.maximum(data_low  - MARGIN, -1.0).astype(np.float32)
act_high  = np.minimum(data_high + MARGIN,  1.0).astype(np.float32)
shield    = SafetyShield(act_low, act_high)


# ============================================================
#  Unified residual trainer  —  method in {"awac", "iql", "td3bc"}
# ============================================================
import copy


def train_residual(method, bc_policy, dataset_path, device=DEVICE,
                   train_steps=10000, seed=51, verbose=True):
    """Train a ResidualPolicy with one of three offline-RL actor updates.

    All three share: frozen BC backbone, twin Q critic, bounded tanh residual.
    They differ in how the critic bootstraps and how the actor is updated:

      awac   : TD critic w/ target policy + smoothing noise; delayed
               advantage-weighted regression toward (a_data - a_bc).
      iql    : expectile V(s); critic bootstraps V(s') (never queries OOD
               actions); advantage-weighted regression, A = Q(s,a) - V(s).
      td3bc  : TD critic (same as awac); delayed deterministic policy
               gradient with per-batch-normalized Q + BC anchor term.
    """
    method = method.lower()
    assert method in ("awac", "iql", "td3bc"), method

    # --- hyperparameters ---
    DELTA_BOUND  = 0.2
    GAMMA        = 0.99
    TAU          = 0.005     # polyak (target Q / target policy)
    ACTOR_LR     = 1e-4
    CRITIC_LR    = 3e-4
    VALUE_LR     = 3e-4
    LAMBDA_REG   = 0.01      # residual-magnitude penalty (on raw_delta)
    # awac / td3bc critic:
    POLICY_NOISE = 0.02
    NOISE_CLIP   = 0.04
    POLICY_FREQ  = 2
    # awac actor:
    AWAC_LAMBDA  = 0.2
    # iql:
    EXPECTILE    = 0.7
    BETA         = 0.2
    ADV_CLIP     = 100.0
    # td3bc actor:
    BC_ALPHA     = 0.5

    torch.manual_seed(seed); np.random.seed(seed)
    residual        = ResidualPolicy(bc_policy, delta_bound=DELTA_BOUND).to(device)
    q_critic        = QCritic().to(device)
    target_q_critic = QCritic().to(device)
    target_q_critic.load_state_dict(q_critic.state_dict())
    for p in target_q_critic.parameters():
        p.requires_grad_(False)

    actor_opt  = torch.optim.Adam(residual.delta_net.parameters(), lr=ACTOR_LR)
    critic_opt = torch.optim.Adam(q_critic.parameters(),           lr=CRITIC_LR)

    if method in ("awac", "td3bc"):
        target_residual = copy.deepcopy(residual).to(device)
        for p in target_residual.parameters():
            p.requires_grad_(False)
    if method == "iql":
        value_net = ValueNet().to(device)
        value_opt = torch.optim.Adam(value_net.parameters(), lr=VALUE_LR)

    loader = DataLoader(LiftPHDataset(dataset_path), batch_size=256,
                        shuffle=True, num_workers=0, drop_last=True)
    _it = iter(loader)

    def next_batch():
        nonlocal _it
        try:
            return next(_it)
        except StopIteration:
            _it = iter(loader)
            return next(_it)

    def norm_obs(o):
        return (o - residual.obs_mean) / residual.obs_std

    actor_loss  = torch.tensor(0.0)
    critic_loss = torch.tensor(0.0)

    for step in tqdm(range(train_steps), desc=f"{method.upper()} training"):
        batch    = next_batch()
        obs      = batch["obs"].to(device)
        action   = batch["action"].to(device)
        reward   = batch["reward"].to(device).unsqueeze(-1)
        next_obs = batch["next_obs"].to(device)
        done     = batch["done"].to(device).unsqueeze(-1)
        nobs, nnext = norm_obs(obs), norm_obs(next_obs)

        if method == "iql":
            # --- Value: expectile regression toward Q(s, a_data) ---
            with torch.no_grad():
                q1_d, q2_d = target_q_critic(nobs, action)
                q_det      = torch.min(q1_d, q2_d)
            v = value_net(nobs)
            value_loss = expectile_loss(q_det - v, EXPECTILE)
            value_opt.zero_grad(set_to_none=True); value_loss.backward(); value_opt.step()

            # --- Q: TD target uses V(s') (never queries OOD actions) ---
            with torch.no_grad():
                v_next   = value_net(nnext)
                q_backup = (reward + GAMMA * (1.0 - done) * v_next).clamp(-100, 100)
            q1, q2 = q_critic(nobs, action)
            critic_loss = F.mse_loss(q1, q_backup) + F.mse_loss(q2, q_backup)
            critic_opt.zero_grad(set_to_none=True); critic_loss.backward(); critic_opt.step()
            with torch.no_grad():
                for tp, p in zip(target_q_critic.parameters(), q_critic.parameters()):
                    tp.mul_(1 - TAU).add_(TAU * p)

            # --- Actor: advantage-weighted regression toward demonstrated correction ---
            with torch.no_grad():
                q1_d, q2_d = target_q_critic(nobs, action)
                adv  = torch.min(q1_d, q2_d) - value_net(nobs)
                w    = torch.exp(adv / BETA).clamp(max=ADV_CLIP)
                a_bc = residual.bc(obs).detach()
            raw      = residual.raw_delta(obs)
            delta    = residual.delta_bound * torch.tanh(raw)
            target_d = (action - a_bc).clamp(-residual.delta_bound, residual.delta_bound)
            actor_loss = (w * ((delta - target_d) ** 2).mean(dim=1, keepdim=True)).mean() \
                         + LAMBDA_REG * (raw ** 2).mean()
            actor_opt.zero_grad(set_to_none=True); actor_loss.backward(); actor_opt.step()
            actor_loss = actor_loss.detach()

        else:  # awac / td3bc share the TD critic with target policy + smoothing
            with torch.no_grad():
                next_a = target_residual(next_obs)
                noise  = (torch.randn_like(next_a) * POLICY_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
                next_a = (next_a + noise).clamp(-1.0, 1.0)
                q1_t, q2_t = target_q_critic(nnext, next_a)
                q_backup   = (reward + GAMMA * (1.0 - done) * torch.min(q1_t, q2_t)).clamp(-100, 100)
            q1, q2 = q_critic(nobs, action)
            critic_loss = F.mse_loss(q1, q_backup) + F.mse_loss(q2, q_backup)
            critic_opt.zero_grad(set_to_none=True); critic_loss.backward(); critic_opt.step()

            if step % POLICY_FREQ == 0:
                if method == "awac":
                    with torch.no_grad():
                        a_bc   = residual.bc(obs).detach()
                        q_data = q_critic.q1_only(nobs, action)
                        v_pi   = q_critic.q1_only(nobs, residual(obs))
                        adv    = q_data - v_pi
                        w      = torch.exp(adv / AWAC_LAMBDA).clamp(max=100.0)
                    raw      = residual.raw_delta(obs)
                    delta    = residual.delta_bound * torch.tanh(raw)
                    target_d = (action - a_bc).clamp(-residual.delta_bound, residual.delta_bound)
                    actor_loss = (w * ((delta - target_d) ** 2).mean(dim=1, keepdim=True)).mean() \
                                 + LAMBDA_REG * (raw ** 2).mean()
                else:  # td3bc
                    raw   = residual.raw_delta(obs)
                    delta = residual.delta_bound * torch.tanh(raw)
                    with torch.no_grad():
                        a_bc = residual.bc(obs).detach()
                    a_pi    = torch.clamp(a_bc + delta, -1.0, 1.0)
                    q_pi    = q_critic.q1_only(nobs, a_pi)
                    lam     = BC_ALPHA / q_pi.abs().mean().detach()
                    bc_term = ((a_pi - action) ** 2).mean()
                    actor_loss = -lam * q_pi.mean() + bc_term + LAMBDA_REG * (raw ** 2).mean()

                actor_opt.zero_grad(set_to_none=True); actor_loss.backward(); actor_opt.step()
                actor_loss = actor_loss.detach()
                with torch.no_grad():
                    for tp, p in zip(target_q_critic.parameters(), q_critic.parameters()):
                        tp.mul_(1 - TAU).add_(TAU * p)
                    for tp, p in zip(target_residual.delta_net.parameters(),
                                     residual.delta_net.parameters()):
                        tp.mul_(1 - TAU).add_(TAU * p)

        if verbose and step % 500 == 0:
            with torch.no_grad():
                q_mean    = q_critic.q1_only(nobs, residual(obs)).mean().item()
                delta_mag = residual.raw_delta(obs).abs().mean().item()
            print(f"[{method:5s}] step {step:5d}  q_mean {q_mean:+.3f}  "
                  f"delta_mag {delta_mag:.4f}  critic {float(critic_loss):.4f}  "
                  f"actor {float(actor_loss):.4f}")

    residual.eval()
    torch.save(residual.state_dict(), f"/content/residual_{method}.pt")
    print(f"{method.upper()} (residual) trained -> /content/residual_{method}.pt")
    return residual


# ============================================================
#  Train every residual method
# ============================================================
TRAIN_STEPS = 10000
METHODS     = ["awac", "iql", "td3bc"]

residuals = {}
for m in METHODS:
    residuals[m] = train_residual(m, bc_policy, DATASET_PATH,
                                  train_steps=TRAIN_STEPS, seed=51)


# ============================================================
#  Evaluate everything under the same harness
#    BC   -> no shield (raw baseline)
#    res* -> shield on (matches original residual eval)
# ============================================================
N_ROLL = 30
EVAL_SEED = 42

results = {}
results["BC"] = evaluate(bc_policy, shield=None, n_rollouts=N_ROLL, seed=EVAL_SEED,
                         save_video="/content/rollout_bc.mp4", label="BC")
for m in METHODS:
    results[m.upper()] = evaluate(residuals[m], shield=shield, n_rollouts=N_ROLL,
                                  seed=EVAL_SEED, save_video=f"/content/rollout_{m}.mp4",
                                  label=m.upper())


# ============================================================
#  FINAL OUTPUT — side-by-side comparison of all methods
# ============================================================
def pcount(m):
    return sum(p.numel() for p in m.parameters())

policies   = {"BC": bc_policy, **{m.upper(): residuals[m] for m in METHODS}}
col_names  = list(results.keys())                 # BC, AWAC, IQL, TD3+BC
metrics    = ["success_rate", "mean_steps_on_success", "p99_latency_ms"]
bc_sr      = results["BC"]["success_rate"]

colw   = 12
header = f"{'Metric':<26}" + "".join(f"{c:>{colw}}" for c in col_names)
line   = "=" * len(header)

print("\n" + line)
print("  COMPARISON: BC baseline vs. residual offline-RL corrections")
print(line)
print(header)
print("-" * len(header))
for k in metrics:
    row = f"{k:<26}" + "".join(f"{results[c][k]:>{colw}.3f}" for c in col_names)
    print(row)

# success-rate delta vs. BC
print("-" * len(header))
drow = f"{'Δ success_rate vs BC':<26}" + "".join(
    f"{results[c]['success_rate'] - bc_sr:>+{colw}.3f}" for c in col_names)
print(drow)

# parameter counts
print("-" * len(header))
prow = f"{'params':<26}" + "".join(f"{pcount(policies[c]):>{colw},}" for c in col_names)
print(prow)
print(line)

# headline winner
best = max(col_names, key=lambda c: results[c]["success_rate"])
print(f"\nBEST: {best}  (success rate {results[best]['success_rate']:.2%}"
      f", {results[best]['success_rate'] - bc_sr:+.2%} vs BC baseline of {bc_sr:.2%})")


# ============================================================
#  (optional) multi-seed robustness — mean ± std success rate
#  Expensive: len(seeds) * n rollouts per method. Tune down if slow.
# ============================================================
def eval_multi(policy, use_shield=False, seeds=(0, 1, 2, 3, 4), n=50):
    sh = shield if use_shield else None
    rs = [evaluate(policy, shield=sh, n_rollouts=n, seed=s)["success_rate"] for s in seeds]
    return float(np.mean(rs)), float(np.std(rs)), rs

RUN_MULTISEED = False   # flip to True for the robustness table
if RUN_MULTISEED:
    print("\n" + "=" * 50)
    print(f"{'Method':<10}{'mean SR':>10}{'std':>10}   per-seed")
    print("-" * 50)
    for name, pol in policies.items():
        mean, std, rs = eval_multi(pol, use_shield=(name != "BC"))
        print(f"{name:<10}{mean:>10.3f}{std:>10.3f}   {[round(x,2) for x in rs]}")
    print("=" * 50)
