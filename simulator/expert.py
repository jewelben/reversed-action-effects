"""Shadow IDM/MOBIL expert with fixed parameters.

A persistent IDMVehicle (the shadow) carries the lateral decision state
(target lane, MOBIL timer). Every policy step it is synced to the ego's
kinematic state and temporarily put in the ego's slot in ``road.vehicles``,
so that neighbour lookups (its own and those MOBIL makes for other cars)
see the ego's real surroundings without the ego appearing as its own
leader. The shadow never moves anything: it only returns an action.

The ego's expert keeps fixed IDM parameters, so expert-only data contain no
exogenous variety.
"""
from __future__ import annotations

import numpy as np
from highway_env.vehicle.behavior import IDMVehicle

# Fixed ego IDM/MOBIL parameters (highway-env defaults, made explicit).
EXPERT_PARAMS = {
    "COMFORT_ACC_MAX": 3.0,
    "COMFORT_ACC_MIN": -5.0,
    "TIME_WANTED": 1.5,
    "DELTA": 4.0,
    "POLITENESS": 0.0,
    "LANE_CHANGE_MIN_ACC_GAIN": 0.2,
    "LANE_CHANGE_MAX_BRAKING_IMPOSED": 2.0,
    "LANE_CHANGE_DELAY": 1.0,
}
EXPERT_TARGET_SPEED = 25.0  # [m/s], mid-range of traffic desired speeds


class ShadowExpert:
    def __init__(
        self,
        env,
        target_speed: float = EXPERT_TARGET_SPEED,
        params: dict | None = None,
        gain: float = 1.0,
        closing_gain: float = 0.0,
    ):
        # closing_gain > 0: alternative high-gain expert that adds
        # -closing_gain * (v_ego - v_leader) when a leader is within 100 m, i.e.
        # raises the feedback gain k on the hidden closing speed directly.
        self.closing_gain = float(closing_gain)
        # gain > 1: the deterministic high-gain expert of the matched-marginal
        # arm (P5). It multiplies the IDM acceleration, i.e. raises the feedback
        # gain on every longitudinal error, and adds no exogenous variance.
        self.gain = float(gain)
        ego = env.vehicle
        self.shadow = IDMVehicle(
            env.road,
            ego.position.copy(),
            heading=ego.heading,
            speed=ego.speed,
            target_lane_index=ego.lane_index,
            target_speed=target_speed,
            enable_lane_change=True,
            timer=1e-9,  # IDMVehicle treats 0 as "unset"; start the MOBIL clock at 0
        )
        for k, v in {**EXPERT_PARAMS, **(params or {})}.items():
            setattr(self.shadow, k, v)
        self.dt = 1.0 / env.config["policy_frequency"]

    def _sync(self, env) -> None:
        ego, sh = env.vehicle, self.shadow
        sh.road = env.road
        sh.position = ego.position.copy()
        sh.heading = ego.heading
        sh.speed = ego.speed
        sh.lane_index = ego.lane_index
        sh.lane = ego.lane
        sh.crashed = ego.crashed

    def act(self, env) -> np.ndarray:
        """Expert action (acceleration [m/s^2], steering [rad]) at the current
        state, before any clipping to the env's action range."""
        self._sync(env)
        ego, sh, road = env.vehicle, self.shadow, env.road
        idx = next(i for i, v in enumerate(road.vehicles) if v is ego)
        road.vehicles[idx] = sh
        invalidate = getattr(road, "invalidate", None)
        if invalidate:
            invalidate()
        try:
            sh.follow_road()
            if sh.enable_lane_change:
                sh.change_lane_policy()
            steering = sh.steering_control(sh.target_lane_index)
            front, rear = road.neighbour_vehicles(sh, sh.lane_index)
            acc = sh.acceleration(ego_vehicle=sh, front_vehicle=front, rear_vehicle=rear)
            if self.closing_gain and front is not None and sh.lane_distance_to(front) < 100.0:
                acc -= self.closing_gain * (sh.speed - front.speed)
            if sh.lane_index != sh.target_lane_index:
                front, rear = road.neighbour_vehicles(sh, sh.target_lane_index)
                acc = min(acc, sh.acceleration(ego_vehicle=sh, front_vehicle=front, rear_vehicle=rear))
        finally:
            road.vehicles[idx] = ego
            if invalidate:
                invalidate()
        sh.timer += self.dt
        return np.array([self.gain * acc, steering], dtype=np.float64)
