import argparse

import isaacgym  # noqa: F401 - must be imported before torch
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aerial_gym.registry.task_registry import task_registry


class ClearanceProbeMLP(nn.Module):
    """Lightweight 2-layer MLP to test linear/nonlinear decodability of ground clearance."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def collect_dataset(num_envs: int, num_steps: int, seed: int):
    """Roll out smooth random exploration and collect synchronized (obs, depth, ground_clearance)."""
    task = task_registry.make_task(
        "navigation_task", seed=seed, num_envs=num_envs, headless=True, use_warp=True
    )
    device = task.device
    task.reset()

    actions = torch.zeros((num_envs, task.task_config.action_space_dim), device=device)
    actions[:, 0] = 0.2  # modest forward speed

    all_obs = []
    all_raw_depth = []
    all_clearance = []
    all_env_ids = []
    all_bottom_hit_frac = []

    env_id_arange = torch.arange(num_envs, device=device)

    with torch.no_grad():
        for _ in range(num_steps):
            rand_act = 2.0 * torch.rand_like(actions) - 1.0
            # Keep forward action biased positive so drones traverse the terrain instead of hovering.
            rand_act[:, 0] = torch.rand(num_envs, device=device) * 1.4 - 0.2
            actions = torch.clamp(0.85 * actions + 0.15 * rand_act, -1.0, 1.0)

            obs_dict, _, terminated, truncated, _ = task.step(actions=actions)

            # Recompute Warp raycast on the post-reset/post-step pose matching obs_dict["observations"].
            task.update_ground_measurement()

            valid = (
                (terminated == 0)
                & (truncated == 0)
                & (task.ground_hit > 0)
                & (task.ground_clearance > 0.1)
                & (task.ground_clearance < 9.0)
            )
            if not torch.any(valid):
                continue

            full_obs = obs_dict["observations"][valid].detach().clone()
            clearance = task.ground_clearance[valid].detach().clone()
            env_ids = env_id_arange[valid]

            depth = task.obs_dict["depth_range_pixels"]
            if depth.ndim == 3:
                depth = depth.unsqueeze(1)
            depth = depth[valid].detach().clone()
            depth = torch.where(depth < 0.0, torch.ones_like(depth), depth)
            depth = torch.clamp(depth, 0.0, 1.0)

            h = depth.shape[-2]
            bottom_quarter = depth[:, :, int(0.75 * h) :, :]
            bottom_hit_frac = (bottom_quarter < 0.99).to(torch.float32).mean(dim=(1, 2, 3))

            pooled_depth = F.adaptive_avg_pool2d(depth, (15, 15)).flatten(1)
            roll_pitch = full_obs[:, 4:6]
            raw_depth_feat = torch.cat([pooled_depth, roll_pitch], dim=-1)

            all_obs.append(full_obs)
            all_raw_depth.append(raw_depth_feat)
            all_clearance.append(clearance)
            all_env_ids.append(env_ids)
            all_bottom_hit_frac.append(bottom_hit_frac)

    return (
        torch.cat(all_obs, dim=0),
        torch.cat(all_raw_depth, dim=0),
        torch.cat(all_clearance, dim=0),
        torch.cat(all_env_ids, dim=0),
        torch.cat(all_bottom_hit_frac, dim=0),
    )


def compute_metrics(y_true: torch.Tensor, y_pred: torch.Tensor):
    err = y_pred - y_true
    mae = err.abs().mean().item()
    rmse = torch.sqrt((err * err).mean()).item()
    ss_res = ((y_true - y_pred) ** 2).sum().item()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum().item()
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-8))

    buckets = {}
    for label, mask in [
        ("< 2.0 m", y_true < 2.0),
        ("2.0 - 3.5 m", (y_true >= 2.0) & (y_true <= 3.5)),
        ("> 3.5 m", y_true > 3.5),
    ]:
        if torch.any(mask):
            buckets[label] = (err[mask].abs().mean().item(), int(mask.sum().item()))
        else:
            buckets[label] = (float("nan"), 0)

    return {"mae": mae, "rmse": rmse, "r2": r2, "buckets": buckets}


def train_and_eval_mlp(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int,
    device: torch.device,
):
    mean = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, keepdim=True).clamp(min=1e-6)
    X_tr = (X_train - mean) / std
    X_te = (X_test - mean) / std

    model = ClearanceProbeMLP(X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)

    n_train = X_tr.shape[0]
    batch_size = min(512, n_train)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            pred = model(X_tr[idx])
            loss = F.mse_loss(pred, y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        test_pred = model(X_te)
    return compute_metrics(y_test, test_pred)


def main():
    parser = argparse.ArgumentParser(
        description="Test whether ground_clearance is observable from VAE latents vs raw depth."
    )
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--num_steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Collecting rollout samples across {args.num_envs} envs x {args.num_steps} steps...")
    full_obs, raw_depth_feat, clearance, env_ids, bottom_hit_frac = collect_dataset(
        args.num_envs, args.num_steps, args.seed
    )

    device = full_obs.device
    split_env = int(0.75 * args.num_envs)
    train_mask = env_ids < split_env
    test_mask = env_ids >= split_env

    y_train = clearance[train_mask]
    y_test = clearance[test_mask]

    print(f"\nDataset: {len(clearance)} valid samples (train={int(train_mask.sum())}, test={int(test_mask.sum())})")
    print(
        f"Ground clearance stats (m): min={clearance.min().item():.2f}, "
        f"mean={clearance.mean().item():.2f}, std={clearance.std().item():.2f}, max={clearance.max().item():.2f}"
    )
    print(
        f"Bottom-25% depth valid-hit fraction (<9.9m): "
        f"overall={100.0 * bottom_hit_frac.mean().item():.1f}% | "
        f"<2m={100.0 * bottom_hit_frac[clearance < 2.0].mean().item() if torch.any(clearance < 2.0) else float('nan'):.1f}% | "
        f">3.5m={100.0 * bottom_hit_frac[clearance > 3.5].mean().item() if torch.any(clearance > 3.5) else float('nan'):.1f}%"
    )

    mean_baseline = torch.full_like(y_test, y_train.mean().item())
    baseline_metrics = compute_metrics(y_test, mean_baseline)

    probes = [
        ("Mean Baseline", None),
        ("State Only (17d)", full_obs[:, :17]),
        ("Frozen VAE Latents Only (64d)", full_obs[:, 17:]),
        ("Full Policy Obs (81d = state+VAE)", full_obs),
        ("Raw Pooled Depth + Roll/Pitch (227d)", raw_depth_feat),
    ]

    results = {}
    print("\n" + "=" * 68)
    print(f"{'Input Features':<38} | {'MAE (m)':>8} | {'RMSE (m)':>8} | {'R^2':>7}")
    print("-" * 68)
    for name, X in probes:
        if X is None:
            m = baseline_metrics
        else:
            m = train_and_eval_mlp(
                X[train_mask], y_train, X[test_mask], y_test, args.epochs, device
            )
        results[name] = m
        print(f"{name:<38} | {m['mae']:>8.3f} | {m['rmse']:>8.3f} | {m['r2']:>7.3f}")
    print("=" * 68)

    print("\nBucketed Test MAE (m):")
    for probe_name in ("Full Policy Obs (81d = state+VAE)", "Raw Pooled Depth + Roll/Pitch (227d)"):
        b = results[probe_name]["buckets"]
        bucket_str = " | ".join(
            f"{lbl}: {val:.3f}m (n={cnt})" for lbl, (val, cnt) in b.items()
        )
        print(f"  {probe_name}: {bucket_str}")

    vae_r2 = results["Full Policy Obs (81d = state+VAE)"]["r2"]
    raw_r2 = results["Raw Pooled Depth + Roll/Pitch (227d)"]["r2"]
    print(f"\nVerdict (vae_r2={vae_r2:.3f}, raw_r2={raw_r2:.3f}):")
    if vae_r2 < 0.35 and raw_r2 < 0.35:
        print(
            "  -> Neither 0-deg raw depth nor frozen VAE can recover ground_clearance reliably.\n"
            "     With horizontal camera pitch + no downward rangefinder, altitude above ground is mostly unobservable."
        )
    elif vae_r2 < 0.35 and raw_r2 >= 0.35:
        print(
            "  -> Raw depth sees ground_clearance better than the frozen indoor VAE!\n"
            "     Training a small CNN/MLP directly on depth (or unfreezing/replacing the VAE) will make height much more observable."
        )
    else:
        print(
            "  -> Full Policy Obs CAN decode ground_clearance (R^2 >= 0.35).\n"
            "     The sensor info is present in obs; failure to hold 1.5 m was caused by RL optimization / entropy blowup / reward balance."
        )


if __name__ == "__main__":
    main()
