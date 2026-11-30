"""Check that the eval env feeds the policy images and state in the dataset convention.

eval_timed.py saves first_obs.npz: the first observation of env 0, after the env
processor and before normalization. This script compares it with frame 0 of the
task episodes in the dataset. For each env camera it scores the correlation with
each dataset camera, as is and flipped. The best match must be the same camera
key with no flip. It also prints each state value against the range of the
dataset frame-0 states, and saves a PNG with the images side by side.

Usage:
    python imitation/check_obs.py runs/imitation/eval/smoke_act/first_obs.npz \
        --episodes runs/imitation/obj0_episodes.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TRANSFORMS = {
    "as is": lambda a: a,
    "rot180": lambda a: a[:, ::-1, ::-1],
    "flip up-down": lambda a: a[:, ::-1, :],
    "flip left-right": lambda a: a[:, :, ::-1],
}


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel() - a.mean()
    b = b.astype(np.float64).ravel() - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first_obs", type=Path)
    ap.add_argument("--episodes", type=Path, required=True, help="JSON from find_episodes.py")
    ap.add_argument("--n", type=int, default=10, help="number of dataset episodes to compare")
    ap.add_argument("--png", type=Path, default=None, help="default: next to first_obs.npz")
    args = ap.parse_args()

    import lerobot.datasets.lerobot_dataset as lds  # type: ignore[import-not-found]

    env = dict(np.load(args.first_obs))
    meta = json.loads(args.episodes.read_text())
    ds = lds.LeRobotDataset(meta["repo_id"], episodes=meta["episode_ids"][: args.n])
    starts = [i for i, f in enumerate(ds.hf_dataset["frame_index"]) if int(f) == 0]
    frames = [ds[i] for i in starts]
    cams = sorted(k for k in frames[0] if k.startswith("observation.images."))
    print(f"env keys: {sorted(env)}")
    print(f"dataset cameras: {cams}, {len(frames)} episodes, frame 0")

    ok = True
    for ek in sorted(k for k in env if k.startswith("observation.images.")):
        img = env[ek]
        if img.ndim == 3 and img.shape[-1] == 3:
            img = img.transpose(2, 0, 1)
        if img.max() > 1.5:
            img = img / 255.0
        scores = []
        for dk in cams:
            for tname, t in TRANSFORMS.items():
                if frames[0][dk].shape != img.shape:
                    continue
                c = np.mean([corr(t(img), f[dk].numpy()) for f in frames])
                scores.append((c, dk, tname))
        scores.sort(reverse=True)
        print(f"\n{ek} shape {img.shape}, range {img.min():.2f} to {img.max():.2f}")
        for c, dk, tname in scores[:4]:
            print(f"  {c:+.3f}  {dk}  {tname}")
        if not scores:
            print("  no dataset camera has the same shape")
            ok = False
            continue
        best = scores[0]
        if best[1] != ek or best[2] != "as is":
            print(f"  MISMATCH: best match is {best[1]} {best[2]}")
            ok = False

    if "observation.state" in env:
        st = np.stack([f["observation.state"].numpy() for f in frames])
        lo, hi = st.min(0), st.max(0)
        print("\nstate dim: env value, dataset frame-0 range")
        for i, v in enumerate(env["observation.state"]):
            flag = "" if lo[i] - 0.05 <= v <= hi[i] + 0.05 else "  OUTSIDE"
            print(f"  {i}: {v:+.4f}  [{lo[i]:+.4f}, {hi[i]:+.4f}]{flag}")
            ok = ok and not flag

    png = args.png or args.first_obs.with_suffix(".png")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, len(cams), figsize=(3.2 * len(cams), 6.4), squeeze=False)
        for j, k in enumerate(cams):
            if k in env:
                e = env[k] if env[k].shape[0] == 3 else env[k].transpose(2, 0, 1)
                axes[0][j].imshow(np.clip(e.transpose(1, 2, 0), 0, 1))
            axes[0][j].set_title(f"env {k.rsplit('.', 1)[-1]}", fontsize=9)
            axes[1][j].imshow(frames[0][k].numpy().transpose(1, 2, 0))
            axes[1][j].set_title(f"dataset {k.rsplit('.', 1)[-1]}", fontsize=9)
            for a in axes[:, j]:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(png, dpi=100)
        print(f"\nWrote {png}")
    except ImportError:
        pass

    print("\nRESULT:", "match" if ok else "CHECK FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
