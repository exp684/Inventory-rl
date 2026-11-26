# Reinforcement learning for inventory control: reproduction of Table 1

This repository reproduces **Table 1** of the paper

> *Beyond Stationary (s,S) Policies: Learning Demand-Dependent Inventory Policies under Correlated and Volatile Demand*, Iván G. Peña-Arenas and Romain Guillaume. Submitted to the 19th IFAC Symposium on Information, Control and Optimisation in Manufacturing (INCOM 2027), Nantes, France.

It evaluates, on the 10 test demand series of the paper, the following policies:
- the best **(s,S)** policy, which is the reference cost;
- the best **(Q,r)** policy;
- the greedy policies of the **trained RL agents** (Expected SARSA with tile coding, three training seeds per instance).

All 14 instances are covered: two demand processes (i.i.d. normal and AR(1)/GARCH(1,1)) times seven cost and scale settings.

The repository contains only the code needed to **evaluate** policies. The training code of the RL agent is not included. The trained agents are distributed as their greedy decision tables (see [Trained RL policies](#trained-rl-policies)).

## Quick start

```bash
pip install -r requirements.txt
python reproduce_table.py            # full table, about one minute
python reproduce_table.py --check    # also compares every per-seed cost with the paper's runs
python reproduce_table.py --only garch_mu5_K20   # a subset of instances
```

The script prints the table and writes two files:
- `results/table1.csv`: one row per instance;
- `results/per_seed_costs.csv`: the annual cost of every policy on every test series.

## Repository layout

```
invrl/
  demand.py      demand generators (i.i.d. normal, AR(1)/GARCH(1,1))
  simulator.py   inventory simulator and annual cost
  policies.py    (s,S), (Q,r) and tabulated RL policies
reproduce_table.py
data/
  instances.json          instance parameters, best (s,S) and (Q,r), test protocol
  rl_policies/<tag>.npz   greedy decision tables of the three trained agents per instance
  expected_results.json   per-seed annual costs obtained in the paper's runs
```

## Model

- **Review and lead time.** Periodic review (one day). Lead time τ = 2 days, i.e. one order in transit.
- **Demand.** Integer daily demand with mean μ and marginal standard deviation 0.4μ.
  - The i.i.d. series is normal.
  - The correlated series is AR(1)/GARCH(1,1) with φ = 0.8, α₁ = 0.1 and β₁ = 0.8.
  - Both series are rounded and truncated at 0.
- **Backorders and bounds.** Unmet demand is backordered. Inventory is bounded:
  - at most 4μ units can be backordered;
  - capacity is 8μ units.
- **Daily cost.** h·I⁺ + p·I⁻ + K·1{q > 0}, with h = 1. The reported cost is the average daily cost times 365.
- **State.** Every policy observes the same state as the RL agent: (inventory position, last demand). The last demand is capped at 3μ.
- **Orders.** Quantities are multiples of a lot of max(1, μ/5) units, with at most 8μ units per order.
- **Instances.** The seven (μ, K, p) settings are: (5, 20, 10), (5, 5, 10), (5, 80, 10), (5, 20, 5), (5, 20, 50), (20, 80, 10) and (100, 400, 10).

## Evaluation protocol

- Every policy is simulated on the same 10 test series, with seeds 1001 to 1010 and 50,000 days each. These series were never used for training or for the grid search.
- The (s,S) and (Q,r) parameters were found by exhaustive grid search on a separate tuning series (seed 7). Only the resulting parameters are provided, in `data/instances.json`.
- Reported quantities:
  - **Cost**: mean annual cost of the best (s,S) over the 10 test series.
  - **RL gap**: (mean cost of the three trained agents / cost of the best (s,S) − 1) × 100.
  - **±**: half-width of the 95% Student interval over the three agents, t₀.₉₇₅,₂ · sd / √3, in % of the (s,S) cost.

## Trained RL policies

Evaluation uses the greedy policy of each trained agent, which takes no exploration. In each state, the agent orders the quantity whose learned action value is highest. Ties are broken towards the smallest quantity.

The state space is finite: (inventory position, last demand) ∈ [−4μ, 8μ] × [0, 3μ]. So the greedy policy is fully described by a table `table[d, NV + 4μ]` that gives the quantity ordered, in units.

For each instance, `data/rl_policies/<tag>.npz` stores:
- `tables`: an array of shape (3, 3μ + 1, 12μ + 1), with one table per training seed;
- `train_seeds`: the training seeds.

Simulating these tables gives the same per-seed costs as the original agents. `python reproduce_table.py --check` verifies this against `data/expected_results.json`.

## Reproducibility notes

- Demand series are generated with `numpy.random.default_rng(seed)`. NumPy does not guarantee identical random streams across all versions. `data/expected_results.json` records the NumPy version used to produce the reference costs. If `--check` reports a mismatch, try that version first.
- The `.npz` files are loaded with `allow_pickle=False`, so no executable object is loaded.

## License


## Citation

