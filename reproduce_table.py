"""Reproduce Table 1 of the paper.

For each of the 14 instances, evaluates on the 10 test demand series (seeds 1001-1010,
50,000 days each):
  - the best (s,S) policy found by grid search (reference cost C_sS);
  - the best (Q,r) policy found by grid search;
  - the greedy policies of the three trained RL agents (training seeds 0, 1, 2).

Usage:
    python reproduce_table.py                  # full table (a few minutes)
    python reproduce_table.py --only garch_mu5 # instances whose tag contains this text
    python reproduce_table.py --check          # also compare every per-seed cost with data/expected_results.json

Outputs results/table1.csv (one row per instance) and results/per_seed_costs.csv.
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from invrl import annual_cost, demand_series, make_classical, policy_table

HERE = os.path.dirname(os.path.abspath(__file__))
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def load_rl_tables(path):
    with np.load(path, allow_pickle=False) as z:
        #seeds = [int(s) for s in z["train_seeds"]]
        #return seeds, [z["tables"][i] for i in range(len(seeds))]
        seeds = []
        for s in z["train_seeds"]:
            seeds.append(int(s))
        policy_tables = []
        for i in range(len(seeds)):
            policy_tables.append(z["tables"][i])
        return seeds, policy_tables


def evaluate_instance(inst, horizon, test_seeds, data_dir):
    env = inst["env"]
    policies = {"sS": make_classical(env, "sS", inst["sS"]),
                "Qr": make_classical(env, "Qr", inst["Qr"])}
    train_seeds, tables = load_rl_tables(os.path.join(data_dir, inst["rl_policies"]))
    # zip parcourt deux séquences en parallèle.
    for s, T in zip(train_seeds, tables):
        expected = (env["dmax"] + 1, env["Imax"] + 1)
        #print("T shape : ", T.shape)
        if T.shape != expected:
            raise ValueError(f"{inst['tag']}: RL table shape {T.shape}, expected {expected}.")
        policies[f"RL_seed{s}"] = policy_table(T)
    costs = {name: [] for name in policies}
    for seed in test_seeds:
        d = demand_series(env, horizon, seed)           # Same demand series for every policy.
        for name, pol in policies.items():
            policy_cost = annual_cost(env, d, pol)      # Computes the anual cost of the policy.
            costs[name].append(policy_cost)
    return costs, train_seeds


def summarize(costs, train_seeds):
    c_ss = float(np.mean(costs["sS"]))
    c_qr = float(np.mean(costs["Qr"]))
    rl = np.array([np.mean(costs[f"RL_seed{s}"]) for s in train_seeds])   # one cost per trained agent
    n = len(rl)
    half = T975[n - 1] * rl.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return {"C_sS": c_ss, "C_Qr": c_qr, "C_RL_per_agent": rl.tolist(),
            "gap_Qr": 100 * (c_qr / c_ss - 1), "gap_RL": 100 * (rl.mean() / c_ss - 1),
            "ci_RL": 100 * half / c_ss}


def check(tag, costs, expected, rtol):
    worst = 0.0
    for name, vals in costs.items():
        ref = expected[tag][name]
        vals = np.array(vals)
        ref = np.array(ref)
        rel = np.max(np.abs(vals - ref) / np.abs(ref))
        worst = max(worst, float(rel))
    return worst <= rtol, worst


def print_table(instances, summ):
    def cell(inst):
        if inst is None or inst["tag"] not in summ:
            return f"{'':>10} {'':>7} {'':>7} {'':>15}"
        s = summ[inst["tag"]]
        ss = f"({inst['sS'][0]},{inst['sS'][1]})"
        rl = f"{s['gap_RL']:+.2f} ± {s['ci_RL']:.2f}"
        return f"{ss:>10} {s['C_sS']:7.0f} {s['gap_Qr']:+7.2f} {rl:>15}"

    rows = {}
    for inst in instances:
        key = (inst["mu"], inst["K"], inst["p"])
        rows.setdefault(key, {})[inst["demand"]] = inst
    head = f"{'(s,S)':>10} {'Cost':>7} {'(Q,r)%':>7} {'RL %':>15}"
    print(f"\n{'':4} {'':10} | {'i.i.d. demand':^42} | {'AR(1)/GARCH(1,1) demand':^42}")
    print(f"{'mu':>4} {'(K;p)':>10} | {head} | {head}")
    print("-" * 104)
    for (mu, K, p), r in rows.items():
        print(f"{mu:>4} {f'({K:g};{p:g})':>10} | {cell(r.get('iid'))} | {cell(r.get('garch'))}")
    print("-" * 104)
    means = []
    for dem in ("iid", "garch"):
        sel = [summ[i["tag"]] for i in instances if i["demand"] == dem and i["tag"] in summ]
        if sel:
            means.append(f"{'':>10} {'':>7} {np.mean([s['gap_Qr'] for s in sel]):+7.2f} "
                         f"{np.mean([s['gap_RL'] for s in sel]):+15.2f}")
        else:
            means.append(" " * 42)
    print(f"{'Mean':<15} | {means[0]} | {means[1]}")
    print("\nCost: annual cost of the best (s,S) on the test series. (Q,r)% and RL%: gap to that cost.")
    print("±: half-width of the 95% Student interval over the trained agents, in % of the (s,S) cost.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--only", default=None, help="evaluate only instances whose tag contains this text")
    ap.add_argument("--check", 
                    default = True,
                    #action="store_true", 
                    help="compare per-seed costs with expected_results.json")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()

    with open(os.path.join(a.data, "instances.json")) as f:
        meta = json.load(f)
    horizon, test_seeds = meta["horizon"], meta["test_seeds"]    
    instances = []
    for i in meta["instances"]:
        if a.only is None or a.only in i["tag"]:
            instances.append(i) 
    if not instances:
        raise SystemExit(f"No instance tag contains {a.only!r}.")
    expected = None
    if a.check:
        with open(os.path.join(a.data, "expected_results.json")) as f:
            expected = json.load(f)["per_seed_costs"]

    print(f"{len(instances)} instances x {len(test_seeds)} test series of {horizon} days")
    summ, per_seed, failures = {}, [], []
    for inst in instances:
        t0 = time.time()
        costs, train_seeds = evaluate_instance(inst, horizon, test_seeds, a.data)
        summ[inst["tag"]] = summarize(costs, train_seeds)
        for name, vals in costs.items():
            for seed, v in zip(test_seeds, vals):
                per_seed.append({"instance": inst["tag"], "policy": name, "test_seed": seed, "annual_cost": v})
        msg = f"  {inst['tag']:<28} {time.time() - t0:5.1f} s"
        if expected is not None:
            ok, worst = check(inst["tag"], costs, expected, a.rtol)
            msg += f"  check: {'OK' if ok else 'MISMATCH'} (max rel. diff {worst:.1e})"
            if not ok:
                failures.append(inst["tag"])
        print(msg, flush=True)

    print_table(instances, summ)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "table1.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "demand", "mu", "K", "p", "s", "S", "C_sS", "Q", "r", "C_Qr",
                    "gap_Qr_pct", "C_RL_agent0", "C_RL_agent1", "C_RL_agent2", "gap_RL_pct", "ci95_RL_pct"])
        for inst in instances:
            s = summ[inst["tag"]]
            rl = (s["C_RL_per_agent"] + [""] * 3)[:3]
            w.writerow([inst["tag"], inst["demand"], inst["mu"], inst["K"], inst["p"], *inst["sS"], s["C_sS"],
                        *inst["Qr"], s["C_Qr"], s["gap_Qr"], *rl, s["gap_RL"], s["ci_RL"]])
    with open(os.path.join(a.out, "per_seed_costs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["instance", "policy", "test_seed", "annual_cost"])
        w.writeheader()
        w.writerows(per_seed)
    print(f"\nWritten: {a.out}/table1.csv and {a.out}/per_seed_costs.csv")
    if expected is not None:
        print("All per-seed costs match." if not failures else f"MISMATCH for: {', '.join(failures)}")
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
