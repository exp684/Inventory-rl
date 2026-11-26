"""Policies with the interface ``state -> order quantity (units)``,
with state = (NV + backorder_level, last demand). Classical policies ignore the last demand.
"""
import numpy as np


def policy_sS(s, S, backorder_level, lot_size=1, c=None):
    """(s,S): if NV <= s, order up to S, in whole lots (at most c lots, as the RL agent)."""
    def pol(state):
        NV = state[0] - backorder_level
        if NV > s:
            return 0
        a = (S - NV) // lot_size
        if c is not None:
            a = min(a, c)
        return a * lot_size
    return pol


def policy_Qr(Q, r, backorder_level):
    """(Q,r): if NV <= r, order Q (a single order of Q, even if NV < r - Q)."""
    def pol(state):
        NV = state[0] - backorder_level
        return Q if NV <= r else 0
    return pol


def policy_table(table):
    """Learned RL policy, stored as its greedy decision table.

    ``table[d, NV + backorder_level]`` is the quantity (units) ordered by the trained agent
    in state (NV, last demand d): argmax over actions of the learned action values,
    ties broken towards the smallest quantity. Shape (dmax + 1, Imax + 1).
    """
    rows = np.asarray(table).tolist()          # nested lists: fast scalar indexing
    def pol(state):
        return rows[state[1]][state[0]]
    return pol


def make_classical(env, name, params):
    """(s,S) or (Q,r) policy for an instance, with the same lot and order bound as the agent."""
    bo = env["backorder_level"]
    lot = int(env["multiple"])
    if name == "sS":
        c = (env["Imax"] - bo) // lot
        return policy_sS(params[0], params[1], bo, lot_size=lot, c=c)
    if name == "Qr":
        return policy_Qr(params[0], params[1], bo)
    raise ValueError(name)
