"""A World is one simulator + expert + dither RNG, copied together for branches.

Excitation (proposal, Method: Excitation axis):
- zero-mean Gaussian dither added to the expert's action, held for one 0.5 s
  model step (a block = 5 policy steps = 25 sim steps), drawn independently
  per dimension, steering at ``steer_ratio`` (0.6) times the longitudinal
  scale in normalized action units;
- executed action = clip(expert + dither) to the env range; the model is given
  the block-mean executed action;
- bursts: expert-only main trajectory; at every block start a deep copy takes
  one dithered block whose transition is stored, then the copy is discarded.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, asdict

import numpy as np

from simulator.env import ICWMHighwayEnv
from simulator.expert import ShadowExpert

ACC_MAX = 5.0  # [m/s^2]
STEER_MAX = 0.15  # [rad]
ACTION_SCALE = np.array([ACC_MAX, STEER_MAX])
POLICY_STEPS_PER_BLOCK = 5  # 0.5 s at 10 Hz
SIM_STEPS_PER_POLICY = 5  # 50 Hz / 10 Hz
SIM_STEPS_PER_BLOCK = POLICY_STEPS_PER_BLOCK * SIM_STEPS_PER_POLICY


@dataclass(frozen=True)
class DitherSpec:
    """sigma_acc in m/s^2. Steering std = steer_ratio * sigma_acc / ACC_MAX * STEER_MAX."""

    sigma_acc: float = 0.0
    steer_ratio: float = 0.6
    accel_only: bool = False  # Tier 2 direction-specific arm

    @property
    def sigma(self) -> np.ndarray:
        s_steer = 0.0 if self.accel_only else self.steer_ratio * self.sigma_acc / ACC_MAX * STEER_MAX
        return np.array([self.sigma_acc, s_steer])

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        return rng.standard_normal(2) * self.sigma

    def to_dict(self) -> dict:
        return asdict(self)


class World:
    def __init__(
        self,
        seed: int,
        env_config: dict | None = None,
        log_states: bool = True,
        expert_gain: float = 1.0,
        expert_closing_gain: float = 0.0,
    ):
        self.seed = int(seed)
        self.env = ICWMHighwayEnv(config=env_config)
        self.env.reset(seed=self.seed)
        self.expert = ShadowExpert(self.env, gain=expert_gain, closing_gain=expert_closing_gain)
        # dither stream is separate from the env's own RNG
        self.rng = np.random.default_rng([self.seed, 7919])
        self.terminated = False
        self.truncated = False
        self.env.state_log = [self.env.snapshot()] if log_states else None

    # -- stepping -------------------------------------------------------------
    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    def step_policy(self, dither: np.ndarray) -> dict:
        expert = self.expert.act(self.env)
        raw = expert + dither
        executed = np.clip(raw, -ACTION_SCALE, ACTION_SCALE)
        _, _, term, trunc, _ = self.env.step(executed / ACTION_SCALE)
        self.terminated |= bool(term)
        self.truncated |= bool(trunc)
        return {
            "expert": expert,
            "executed": executed,
            "clipped": np.abs(raw) > ACTION_SCALE,
        }

    def run_block(self, dither: np.ndarray) -> dict:
        """Up to POLICY_STEPS_PER_BLOCK policy steps with the dither held fixed."""
        rec = {k: np.full((POLICY_STEPS_PER_BLOCK, 2), np.nan) for k in ("expert", "executed")}
        rec["clipped"] = np.zeros((POLICY_STEPS_PER_BLOCK, 2), dtype=bool)
        n = 0
        while n < POLICY_STEPS_PER_BLOCK and not self.done:
            r = self.step_policy(dither)
            for k in ("expert", "executed", "clipped"):
                rec[k][n] = r[k]
            n += 1
        rec["n_steps"] = n
        rec["dither"] = np.asarray(dither, dtype=np.float64)
        rec["mean_executed"] = np.nanmean(rec["executed"][:n], axis=0) if n else np.full(2, np.nan)
        rec["terminated"] = self.terminated
        return rec

    # -- branching ------------------------------------------------------------
    def branch(self, log_states: bool = True) -> "World":
        """Exact copy of simulator, expert and RNG state (without the log)."""
        log = self.env.state_log
        self.env.state_log = None
        try:
            b = copy.deepcopy(self)
        finally:
            self.env.state_log = log
        b.env.state_log = [b.env.snapshot()] if log_states else None
        return b

    # -- diagnostics ----------------------------------------------------------
    def crash_or_offroad(self) -> str:
        v = self.env.vehicle
        if v.crashed:
            return "crash"
        if not v.on_road:
            return "offroad"
        return ""
