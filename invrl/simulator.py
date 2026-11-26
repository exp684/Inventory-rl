"""Periodic-review inventory simulator used for every evaluation in the paper.

State observed by every policy (the same as the RL agent's state):
    state = (NV + backorder_level, min(last demand, dmax)),
where NV is the inventory position (on hand - backorders + in transit), clipped to
[-backorder_level, capacity], with capacity = Imax - backorder_level.

Sequence of events in day t:
    1. the policy chooses an order quantity q_t (units) from the current state;
    2. the oldest order in transit arrives, demand d_t is served (unmet demand is backordered);
    3. q_t enters the transit pipeline (it arrives lead_time days later);
    4. inventory is clipped to [-backorder_level, capacity];
    5. cost h * I^+ + p * I^- + K * 1{q_t > 0} is charged.
The reported cost is the average daily cost times 365.
"""
from collections import deque

from .demand import generate


def demand_series(env, horizon, seed):
    """Demand series of an instance for one test seed (as a list of Python ints)."""
    return generate(env["demand_type"], env["mean"], env["std_dev"], horizon, seed).tolist()


def annual_cost(env, demand, policy):
    """Annual cost of ``policy`` (state -> units) on the demand series ``demand``."""
    bo = env["backorder_level"]
    cap = env["Imax"] - bo
    L = env["lead_time"]
    if L < 1:
        raise ValueError("lead_time must be >= 1 (tau = lead_time + 1 days).")
    if env.get("excess_cost", 0) != 0:
        raise ValueError("excess_cost is not used in the paper and must be 0.")
    h, p, K = env["holding_cost"], env["backorder_cost"], env["Fixed_cost"]
    dmax = env["dmax"]

    inv = 0
    transit = deque([0] * L, maxlen=L)
    state = (bo, env["d0"])
    acc = 0
    for d in demand:
        q = policy(state)
        arrival = transit.popleft()
        inv += arrival - d
        transit.append(q)
        inv = min(max(inv, -bo), cap)
        acc += max(inv, 0) * h + max(-inv, 0) * p + (K if q > 0 else 0)
        nv = min(max(inv + sum(transit), -bo), cap)
        state = (nv + bo, min(int(d), dmax))
    return acc * 365 / len(demand)
