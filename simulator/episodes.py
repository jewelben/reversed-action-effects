"""Episode generators and the on-disk format.

One episode -> one compressed .npz with:
  states            (T+1, N, 8) float32  main trajectory at 50 Hz (STATE_FIELDS), ego in row 0
  block_expert      (B, 5, 2)   expert action at each policy step  [m/s^2, rad]
  block_executed    (B, 5, 2)   executed action after clipping      (NaN after termination)
  block_clipped     (B, 5, 2)   bool, executed action hit the range limit
  block_dither      (B, 2)      dither held over the block
  block_mean        (B, 2)      block-mean executed action (what the predictor sees)
  block_nsteps      (B,)        policy steps actually run in the block
  block_start       (B,)        index into ``states`` where the block starts (= 25 b)
and, for burst episodes, one branch per main block:
  branch_states     (B, 26, N, 8) branch trajectory over its block, from the shared start state
  branch_executed / branch_clipped / branch_dither / branch_mean / branch_nsteps / branch_terminated
plus ``meta`` (JSON string): seed, arm, dither spec, termination reason, versions.

The rasterizer renders observations from ``states`` (and ``branch_states``):
frame k of the 25 fps camera is sim step 2k; sub-frames come from
interpolating neighbouring sim steps.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from simulator.world import (
    World,
    DitherSpec,
    POLICY_STEPS_PER_BLOCK,
    SIM_STEPS_PER_BLOCK,
)

BLOCK_KEYS = ("expert", "executed", "clipped")


def _versions() -> dict:
    import gymnasium
    import highway_env

    return {"highway_env": getattr(highway_env, "__version__", "?"), "gymnasium": gymnasium.__version__, "numpy": np.__version__}


def _stack_blocks(recs: list[dict], prefix: str) -> dict:
    out = {}
    for k in ("executed", "clipped"):
        out[f"{prefix}_{k}"] = np.stack([r[k] for r in recs]) if recs else np.zeros((0, POLICY_STEPS_PER_BLOCK, 2))
    out[f"{prefix}_dither"] = np.stack([r["dither"] for r in recs]) if recs else np.zeros((0, 2))
    out[f"{prefix}_mean"] = np.stack([r["mean_executed"] for r in recs]) if recs else np.zeros((0, 2))
    out[f"{prefix}_nsteps"] = np.array([r["n_steps"] for r in recs], dtype=np.int16)
    return out


def run_continuous(
    seed: int,
    dither: DitherSpec,
    env_config: dict | None = None,
    log_states: bool = True,
    expert_gain: float = 1.0,
    expert_closing_gain: float = 0.0,
) -> dict:
    """Expert + always-on held-block dither (sigma_acc=0 gives expert-only data;
    expert_gain > 1 with sigma_acc=0 gives the matched-marginal high-gain arm)."""
    w = World(seed, env_config=env_config, log_states=log_states, expert_gain=expert_gain,
              expert_closing_gain=expert_closing_gain)
    recs = []
    while not w.done:
        d = dither.draw(w.rng) if dither.sigma_acc > 0 else np.zeros(2)
        recs.append(w.run_block(d))
    out = _stack_blocks(recs, "block")
    out["block_expert"] = np.stack([r["expert"] for r in recs])
    out["block_start"] = np.arange(len(recs), dtype=np.int32) * SIM_STEPS_PER_BLOCK
    if log_states:
        out["states"] = np.stack(w.env.state_log).astype(np.float32)
    out["meta"] = json.dumps(
        {
            "seed": seed,
            "arm": "continuous" if dither.sigma_acc > 0 else ("highgain" if (expert_gain != 1.0 or expert_closing_gain) else "expert"),
            "dither": dither.to_dict(),
            "expert_gain": expert_gain,
            "expert_closing_gain": expert_closing_gain,
            "terminated": w.terminated,
            "truncated": w.truncated,
            "termination": w.crash_or_offroad(),
            "env_config": {**(env_config or {}), "vehicles_density": w.env.config["vehicles_density"]},
            "versions": _versions(),
        }
    )
    return out


def run_burst(seed: int, dither: DitherSpec, env_config: dict | None = None, log_states: bool = True) -> dict:
    """Expert-only main trajectory; a one-block dithered branch at every block start."""
    w = World(seed, env_config=env_config, log_states=log_states)
    main, branches, branch_states, branch_term = [], [], [], []
    while not w.done:
        d = dither.draw(w.rng)
        b = w.branch(log_states=log_states)
        br = b.run_block(d)
        branches.append(br)
        branch_term.append(b.terminated)
        if log_states:
            st = np.stack(b.env.state_log)
            if st.shape[0] < SIM_STEPS_PER_BLOCK + 1:  # branch terminated early: pad with last state
                st = np.concatenate([st, np.repeat(st[-1:], SIM_STEPS_PER_BLOCK + 1 - st.shape[0], axis=0)])
            branch_states.append(st.astype(np.float32))
        del b
        main.append(w.run_block(np.zeros(2)))
    out = _stack_blocks(main, "block")
    out["block_expert"] = np.stack([r["expert"] for r in main])
    out["block_start"] = np.arange(len(main), dtype=np.int32) * SIM_STEPS_PER_BLOCK
    out.update(_stack_blocks(branches, "branch"))
    out["branch_terminated"] = np.array(branch_term, dtype=bool)
    if log_states:
        out["states"] = np.stack(w.env.state_log).astype(np.float32)
        out["branch_states"] = np.stack(branch_states)
    out["meta"] = json.dumps(
        {
            "seed": seed,
            "arm": "burst",
            "dither": dither.to_dict(),
            "terminated": w.terminated,
            "truncated": w.truncated,
            "termination": w.crash_or_offroad(),
            "env_config": {**(env_config or {}), "vehicles_density": w.env.config["vehicles_density"]},
            "versions": _versions(),
        }
    )
    return out


def save_episode(ep: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **ep)
    os.replace(tmp, path)


def summarize(ep: dict) -> dict:
    """Clip and termination stats used for the level caps (10% clip, 5% terminations)."""
    meta = json.loads(str(ep["meta"]))
    n = ep["block_nsteps"].astype(int)
    mask = np.arange(POLICY_STEPS_PER_BLOCK)[None, :] < n[:, None]
    clipped = ep["block_clipped"][mask]
    s = {
        "seed": meta["seed"],
        "arm": meta["arm"],
        "sigma_acc": meta["dither"]["sigma_acc"],
        "blocks": int(len(n)),
        "policy_steps": int(n.sum()),
        "clip_frac_any": float(clipped.any(axis=-1).mean()) if clipped.size else 0.0,
        "clip_frac_acc": float(clipped[:, 0].mean()) if clipped.size else 0.0,
        "terminated": bool(meta["terminated"]),
        "termination": meta["termination"],
    }
    if "branch_terminated" in ep:
        bm = np.arange(POLICY_STEPS_PER_BLOCK)[None, :] < ep["branch_nsteps"].astype(int)[:, None]
        bc = ep["branch_clipped"][bm]
        s["branch_clip_frac_any"] = float(bc.any(axis=-1).mean()) if bc.size else 0.0
        s["branch_term_frac"] = float(ep["branch_terminated"].mean())
    return s


def timed(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t
