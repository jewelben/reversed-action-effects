"""Vectorized drop-in for highway_env's Road on straight multi-lane highways.

Two O(N^2) Python loops dominate highway-env at 50 Hz with 50 cars:
- ``neighbour_vehicles`` scans every car with a per-car lane projection;
- ``Road.step`` calls ``handle_collisions`` on every pair, although only
  cars with ``check_collisions`` (the ego) can collide.

On a single straight segment (``RoadNetwork.straight_road_network``) both can
be done with the same semantics: the projection is a dot product, the lane
test is the same inequality, ties resolve as in the original loop, and only
pairs where at least one car checks collisions are tested, in the original
order. ``tests/test_simulator.py`` checks trajectories match the original.

Positions only change in ``step``, so they are cached per tick; anything that
swaps entries of ``road.vehicles`` (the shadow expert) must call
``invalidate()``.
"""
from __future__ import annotations

import numpy as np
from highway_env.road.lane import StraightLane
from highway_env.road.road import Road


class FastRoad(Road):
    _MARGIN = 1.0  # same margin highway_env uses in neighbour_vehicles

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tick = 0
        self._cache_key = None
        self._P = None
        self._vs = None
        self._straight_only = self._check_straight()

    def _check_straight(self) -> bool:
        g = self.network.graph
        lanes = [l for to in g.values() for ls in to.values() for l in ls]
        n_edges = sum(len(to) for to in g.values())
        return n_edges == 1 and all(isinstance(l, StraightLane) for l in lanes)

    def invalidate(self) -> None:
        self._cache_key = None

    def _positions(self):
        key = (self._tick, len(self.vehicles), len(self.objects))
        if self._cache_key != key:
            self._vs = list(self.vehicles) + list(self.objects)
            self._P = np.array([v.position for v in self._vs], dtype=np.float64).reshape(-1, 2)
            self._cache_key = key
        return self._vs, self._P

    def neighbour_vehicles(self, vehicle, lane_index=None):
        if not self._straight_only:
            return super().neighbour_vehicles(vehicle, lane_index)
        lane_index = lane_index or vehicle.lane_index
        if not lane_index:
            return None, None
        lane = self.network.get_lane(lane_index)
        s = lane.local_coordinates(vehicle.position)[0]
        vs, P = self._positions()
        if len(vs) == 0:
            return None, None
        d0 = P[:, 0] - lane.start[0]
        d1 = P[:, 1] - lane.start[1]
        sv = d0 * lane.direction[0] + d1 * lane.direction[1]
        lat = d0 * lane.direction_lateral[0] + d1 * lane.direction_lateral[1]
        on = (np.abs(lat) <= lane.width / 2 + self._MARGIN) & (sv >= -lane.VEHICLE_LENGTH) & (
            sv < lane.length + lane.VEHICLE_LENGTH
        )
        for i, v in enumerate(vs):  # exclude self (and landmarks, as the original does)
            if v is vehicle:
                on[i] = False
        front = on & (sv >= s)
        rear = on & (sv < s)
        v_front = v_rear = None
        if front.any():
            idx = np.flatnonzero(front)
            m = sv[idx].min()
            v_front = vs[idx[sv[idx] == m][-1]]  # original: later equal value wins
        if rear.any():
            idx = np.flatnonzero(rear)
            m = sv[idx].max()
            v_rear = vs[idx[sv[idx] == m][0]]  # original: first equal value wins
        return v_front, v_rear

    _BROADPHASE_MARGIN = 1.0  # [m] conservative slack on highway_env's own spherical pre-check

    def step(self, dt: float) -> None:
        for vehicle in self.vehicles:
            vehicle.step(dt)
        self._tick += 1
        vs = self.vehicles
        n = len(vs)
        if n > 1:
            # highway_env's _is_colliding returns (False, False, 0) without side
            # effects when |p_j - p_i| > (diag_i + diag_j)/2 + speed_i*dt, and
            # handle_collisions skips pairs where neither car checks collisions.
            # Only pairs that could pass both tests are handed to the original
            # code, in the original (i, j) order.
            P = np.array([v.position for v in vs], dtype=np.float64)
            diag = np.array([getattr(v, "diagonal", 0.0) for v in vs])
            speed = np.abs(np.array([getattr(v, "speed", 0.0) for v in vs]))
            chk = np.array([bool(getattr(v, "check_collisions", True)) for v in vs])
            D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
            thr = (diag[:, None] + diag[None, :]) / 2 + speed[:, None] * dt + self._BROADPHASE_MARGIN
            cand = np.triu((D <= thr) & (chk[:, None] | chk[None, :]), k=1)
            for i, j in np.argwhere(cand):
                vs[i].handle_collisions(vs[j], dt)
        for vehicle in vs:
            for other in self.objects:
                vehicle.handle_collisions(other, dt)
