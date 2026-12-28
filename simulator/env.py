"""highway-env configured as in the proposal (Method: Simulator and expert).

- continuous acceleration (+-5 m/s^2) and steering (+-0.15 rad)
- 10 Hz policy rate, 50 Hz simulation rate (25 fps frame times fall on sim steps)
- traffic: highway-env randomizes only the IDM exponent, so we also draw each
  traffic vehicle's time headway (1.0-2.0 s) and desired speed (20-30 m/s)
- full simulator state logged at every 50 Hz sim step, for the rasterizer
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from gymnasium import spaces
from highway_env.envs.highway_env import HighwayEnv
from highway_env.road.road import RoadNetwork

from simulator.fastroad import FastRoad

# Columns of one logged vehicle row. Row 0 of every snapshot is the ego.
CONFIG_PATH = Path(__file__).with_name("highway.json")


STATE_FIELDS = ("vid", "x", "y", "heading", "speed", "length", "width", "lane")


class _NullObservation:
    """highway-env's Kinematics observation builds a pandas frame every step;
    we never use it (observations are rendered later from logged state)."""

    def __init__(self, env):
        self.env = env

    def space(self):
        return spaces.Box(0.0, 0.0, shape=(1,), dtype=np.float32)

    def observe(self):
        return np.zeros(1, dtype=np.float32)


class ICWMHighwayEnv(HighwayEnv):
    @classmethod
    def default_config(cls) -> dict:
        cfg = super().default_config()
        cfg.update(
            {
                "action": {
                    "type": "ContinuousAction",
                    "acceleration_range": [-5.0, 5.0],
                    "steering_range": [-0.15, 0.15],
                    "longitudinal": True,
                    "lateral": True,
                    "clip": True,
                },
                "simulation_frequency": 50,
                "policy_frequency": 10,
                "lanes_count": 4,  # 4 x 4 m = the 16 m carriageway in the camera spec
                "vehicles_count": 50,
                "duration": 40,  # [s]
                "offroad_terminal": True,  # lane departures count as terminations
                "traffic_time_headway_range": [1.0, 2.0],
                "traffic_desired_speed_range": [20.0, 30.0],
                "fast_road": True,  # vectorized Road, same trajectories (tests/test_simulator.py)
            }
        )
        shared = json.loads(CONFIG_PATH.read_text())
        cfg["action"].update(shared.pop("action"))
        cfg.update(shared)
        return cfg

    def __init__(self, config: dict | None = None, render_mode: str | None = None):
        self.state_log: list[np.ndarray] | None = None
        super().__init__(config=config, render_mode=render_mode)

    # -- spaces ---------------------------------------------------------------
    def define_spaces(self) -> None:
        super().define_spaces()
        self.observation_type = _NullObservation(self)
        self.observation_space = self.observation_type.space()

    # -- road -----------------------------------------------------------------
    def _create_road(self) -> None:
        if not self.config["fast_road"]:
            return super()._create_road()
        self.road = FastRoad(
            network=RoadNetwork.straight_road_network(self.config["lanes_count"], speed_limit=30),
            np_random=self.np_random,
            record_history=self.config["show_trajectories"],
            neighbour_vehicles_connected_lanes=self.config["neighbour_vehicles_connected_lanes"],
        )

    # -- traffic --------------------------------------------------------------
    def _create_vehicles(self) -> None:
        super()._create_vehicles()
        rng = self.np_random
        th = self.config["traffic_time_headway_range"]
        ds = self.config["traffic_desired_speed_range"]
        for i, v in enumerate(self.road.vehicles):
            v.icwm_id = i  # stable id for logging; ego is created first (id 0)
            if v in self.controlled_vehicles:
                continue
            v.TIME_WANTED = float(rng.uniform(*th))
            v.target_speed = float(rng.uniform(*ds))

    # -- logging --------------------------------------------------------------
    def snapshot(self) -> np.ndarray:
        """(N, len(STATE_FIELDS)) float64 array, ego first."""
        ego = self.vehicle
        vs = [ego] + [v for v in self.road.vehicles if v is not ego]
        out = np.empty((len(vs), len(STATE_FIELDS)), dtype=np.float64)
        for r, v in enumerate(vs):
            li = v.lane_index[2] if v.lane_index is not None else -1
            out[r] = (
                getattr(v, "icwm_id", -1),
                v.position[0],
                v.position[1],
                v.heading,
                v.speed,
                v.LENGTH,
                v.WIDTH,
                li,
            )
        return out

    def _simulate(self, action=None) -> None:
        """Same as AbstractEnv._simulate, plus a state snapshot after every
        simulation step when ``state_log`` is a list."""
        frames = int(self.config["simulation_frequency"] // self.config["policy_frequency"])
        for frame in range(frames):
            if (
                action is not None
                and not self.config["manual_control"]
                and self.steps % frames == 0
            ):
                self.action_type.act(action)
            self.road.act()
            self.road.step(1 / self.config["simulation_frequency"])
            self.steps += 1
            if self.state_log is not None:
                self.state_log.append(self.snapshot())
        self.enable_auto_render = False
