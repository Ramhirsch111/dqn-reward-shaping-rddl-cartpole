# DQN with Reward Shaping in RDDL CartPole

This project implements a Deep Q-Network (DQN) agent for an RDDL-based CartPole environment using [pyRDDLGym](https://github.com/pyrddlgym-project/pyRDDLGym). It compares a baseline reward setting with a modified environment that adds a do-nothing action and uses state-based reward shaping. The goal is to study how reward design affects learning behavior, stability, and evaluation performance.

---

## What's in this project

| Component | Description |
|---|---|
| Modified RDDL domains | CartPole with a 3rd "do nothing" action and two reward functions |
| DQN implementation | Q-network, target network, replay buffer, epsilon-greedy in PyTorch |
| Training loop | Episode-based with 1,000 evaluation checkpoints per environment |
| Results | CSV logs and learning-curve plots from a full 10,000-episode run |
| Documentation | Method writeup, theoretical analysis, and honest results discussion |

---

## Method Summary

The standard CartPole domain has two actions (push left / push right). This project extends it with a third **do-nothing** action that applies zero force. Two reward variants are compared:

- **Baseline**: `+1` per surviving step.
- **Shaped**: `−pos² − vel² − ang-pos² − ang-vel² − 0.1·(force/FORCE_MAG)²` — quadratic penalties on all state variables and force use.

The DQN agent is a two-hidden-layer MLP (64 units each). It uses:
- **Experience replay** — 10,000-transition circular buffer to break correlation.
- **Target network** — hard copy every 100 gradient steps to stabilize TD targets.
- **Epsilon-greedy exploration** — linear decay from 1.0 to 0.05 over 4,000 episodes.
- **Huber loss** and Adam optimizer.

Full method details: [docs/method.md](docs/method.md)

---

## Repository Structure

```
.
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── rddl/
│   ├── original/           # unmodified cart_pole_discrete domain (reference)
│   │   └── domain.rddl
│   ├── baseline/           # do-nothing action + +1/step reward
│   │   ├── domain.rddl
│   │   └── instance.rddl
│   └── shaped/             # do-nothing action + shaped quadratic reward
│       ├── domain.rddl
│       └── instance.rddl
├── src/
│   └── dqn_rddl_cartpole/
│       ├── config.py        hyperparameters and file paths
│       ├── q_network.py     two-hidden-layer MLP
│       ├── replay_buffer.py circular experience replay
│       ├── dqn_agent.py     DQN agent with target network and epsilon-greedy
│       ├── env_utils.py     env loading, obs parsing, action mapping, random init
│       ├── train.py         episode-based training loop
│       ├── evaluate.py      pure-exploitation evaluation
│       ├── plotting.py      learning-curve plots
│       └── main.py          CLI entry point
├── results/
│   ├── csv/
│   │   ├── original_reward_results.csv   1,000 evaluation checkpoints
│   │   └── shaped_reward_results.csv     1,000 evaluation checkpoints
│   └── plots/
│       ├── original_reward_plot.png
│       ├── shaped_reward_plot.png
│       └── comparison_plot.png
├── docs/
│   ├── method.md            DQN implementation and theoretical analysis
│   └── results.md           Experiment results and convergence discussion
└── scripts/
    └── validate_envs.py     environment sanity checks
```

---

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Tested with Python 3.12, pyRDDLGym 2.5, PyTorch 2.9.

---

## Running Training

```bash
# Full run — both environments, 10,000 episodes each
python -m dqn_rddl_cartpole.main --env both

# Baseline reward only
python -m dqn_rddl_cartpole.main --env baseline

# Shaped reward only
python -m dqn_rddl_cartpole.main --env shaped

# Quick smoke test — 20 episodes, checks that everything runs
python -m dqn_rddl_cartpole.main --env both --episodes 20

# Verify all 3 actions load without error
python -m dqn_rddl_cartpole.main --sanity-check
```

> **Note:** The full 10,000-episode run took approximately 7–15 minutes per environment on CPU (machine-dependent).

---

## Reproducing Results

The pre-generated results in `results/` were produced with:

```bash
python -m dqn_rddl_cartpole.main --env both --seed 42
```

Re-running with `--seed 42` should reproduce the same learning curves up to floating-point precision on the same hardware and PyTorch version. On different hardware or with a different CUDA availability, minor numerical differences may appear.

---

## Results

Learning curves from 1,000 evaluation checkpoints per environment (evaluated after every 10 training episodes, 10 greedy episodes per checkpoint):

| Environment | Peak eval reward | Final eval reward (ep. 10,000) |
|---|---|---|
| Baseline (+1/step) | +200 ± 0 (~ep. 430) | +10.7 ± 0.9 |
| Shaped (quadratic) | ~−4 (~ep. 100–150) | −32.9 ± 4.7 |

Key observations:
- The baseline agent learns fast, hits the maximum possible reward (~430 episodes), then experiences catastrophic forgetting.
- The shaped agent maintains consistent early behavior but never learns a stable good policy. A reward-spike anomaly at ~episode 400 reveals a reward-shaping failure mode.
- Neither agent achieves stable long-run convergence within 10,000 episodes.

Full discussion: [docs/results.md](docs/results.md)

---

## Key Takeaways

1. **DQN can solve CartPole quickly** under a simple survival reward — optimal performance appears within ~450 episodes.
2. **Catastrophic forgetting is a real problem** in long DQN runs without mechanisms to protect good experiences in the replay buffer.
3. **Reward shaping introduces subtle failure modes.** A reward that penalizes state deviations does not necessarily encourage the agent to minimize episode length — long survival in a bad state accumulates a large negative reward, which the agent may inadvertently target.
4. **The RDDL do-nothing action modification is straightforward** — a single `else-if` branch in the force CPF, a change to the action precondition, and a Python action mapping.

---

## Limitations

- Single random seed (42); no multi-seed variance characterization.
- No hyperparameter tuning; the degradation in the baseline run is a known DQN failure mode that better hyperparameters could mitigate.
- Random initial state injection uses an internal pyRDDLGym API (`env.sampler.subs`) that is not officially documented and may change in future versions.

---

## Attribution

The original `cart_pole_discrete` RDDL domain is from the [pyRDDLGym examples repository](https://github.com/pyrddlgym-project/pyRDDLGym), originally authored by Mike Gimelfarb. The unmodified domain is preserved in `rddl/original/domain.rddl` for reference.

---

## License

MIT — see [LICENSE](LICENSE).
