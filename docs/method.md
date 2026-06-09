# Method

## Overview

This project trains a Deep Q-Network (DQN) agent on two variants of a CartPole environment defined in RDDL (Relational Dynamic Influence Diagram Language) and executed via pyRDDLGym. The two variants share the same state space, action space, and dynamics — they differ only in their reward function. This isolates the effect of reward design on learning behavior.

---

## Environment

### State Space

The CartPole state is a 4-dimensional continuous vector:

| Variable | Description |
|---|---|
| `pos` | Cart position along the track |
| `vel` | Cart velocity |
| `ang-pos` | Pole angle from vertical |
| `ang-vel` | Pole angular velocity |

An episode terminates when `|pos| > 2.4` or `|ang-pos| > 0.2094 rad`.

### Action Space

The original CartPole domain provides two actions: push left and push right. This project extends the action space with a third **do-nothing** action that applies zero force to the cart. The RDDL action fluent is `force-side` (integer):

| Value | Action | Force applied |
|---|---|---|
| 0 | Push left | −FORCE_MAG (−10 N) |
| 1 | Push right | +FORCE_MAG (+10 N) |
| 2 | Do nothing | 0 N |

The Python agent maps integer action IDs directly: `{"force-side": action_id}`.

### RDDL Modifications

Three changes were made to the original `cart_pole_discrete` domain to add the do-nothing action:

1. **Force CPF**: added an `else-if (force-side == 2) then 0.0` branch.
2. **Action preconditions**: changed `force-side <= 1` to `force-side <= 2`.
3. **Comment**: updated action fluent description.

The physical dynamics (Euler-Lagrange equations) are unchanged. When `force = 0`, the cart receives no external push but the pole continues to evolve under gravity.

### Reward Variants

#### Baseline reward

```
reward = +1 per surviving step
```

The agent receives a constant +1 for every step the episode continues. Maximum accumulated reward per episode = 200 (the horizon limit).

#### Shaped reward

```
r_t = -pos² - vel² - ang-pos² - ang-vel² - 0.1 * (force / FORCE_MAG)²
```

All terms are non-positive. The reward is zero only when the system is perfectly balanced and stationary with no force. As any state variable deviates from zero, the reward becomes increasingly negative:

- `−pos²` penalizes cart position away from center.
- `−vel²` penalizes cart velocity.
- `−ang-pos²` penalizes pole angle from upright.
- `−ang-vel²` penalizes pole angular velocity.
- `−0.1*(force/FORCE_MAG)²` adds a small efficiency penalty for applying force.

The `force` intermediate fluent is computed in the CPF section before the reward is evaluated, so referencing it in the RDDL reward expression is valid.

---

## DQN Implementation

### Q-Network

The Q-function is approximated by a two-hidden-layer MLP (`src/dqn_rddl_cartpole/q_network.py`):

```
Linear(4, 64) → ReLU → Linear(64, 64) → ReLU → Linear(64, 3)
```

The network takes the state vector as input and outputs Q-values for all three actions simultaneously. This `q̂(s; w) ∈ ℝ^|A|` representation allows greedy action selection with a single forward pass: `argmax_a Q(s, a; w)`.

### Target Network

Two separate QNetwork instances are maintained:

- **Online network** `q_net` (parameters `w`): updated by gradient descent every step.
- **Target network** `target_net` (parameters `w⁻`): a periodic hard copy of `q_net`.

The target network is updated every `C = 100` gradient steps via a hard copy `w⁻ ← w`. Between updates, `w⁻` is frozen. This converts the unstable semi-gradient Q-learning update into a proper SGD step on a well-defined objective (see theoretical analysis below).

### Replay Buffer

Transitions `(s, a, r, s', done)` are stored in a fixed-capacity circular buffer (capacity = 10,000). Training does not begin until the buffer contains at least 200 transitions. Random mini-batch sampling breaks temporal correlations between consecutive transitions, stabilizing training.

### Epsilon-Greedy Exploration

The agent selects actions via `sample_action(state, Explore)`:

- `Explore=True` (training): with probability ε, select a random action; otherwise `argmax Q`.
- `Explore=False` (evaluation): always `argmax Q`.

Epsilon decays linearly from 1.0 to 0.05 over the first 4,000 completed training episodes, then stays at 0.05.

### Loss and Optimizer

- **Loss**: Huber loss (SmoothL1). Behaves like L2 for small TD errors, L1 for large errors.
- **Optimizer**: Adam, learning rate = 1e-3.
- **Gradient clipping**: max norm = 10, applied per step.

### TD Target

For each mini-batch transition `(s, a, r, s', done)`:

```
y = r + γ × max_{a'} Q̂(s', a'; w⁻) × (1 − done)
```

The gradient is computed only through the online network `Q̂(s, a; w)`, not through the target.

---

## Theoretical Background

### Why the vector output `q̂(s; w) ∈ ℝ^|A|` is useful

Representing the Q-function as a vector output allows the greedy action to be selected with a **single forward pass**. For a state `s`, the network computes `Q(s, a; w)` for all `a ∈ A` simultaneously. The greedy action is the argmax of the output vector — a single operation with no additional inference. If the output were scalar `q̂(s, a; w)`, computing the greedy action would require `|A|` separate forward passes.

### Is standard Q-learning (no target network) SGD on L(w)?

**No.** The loss is:

```
L(w) = E[(r + γ max_{a'} q̂(s', a'; w) − q̂(s, a; w))²]
```

The full gradient is:

```
∇_w L(w) = 2 [r + γ max_{a'} q̂(s', a'; w) − q̂(s, a; w)]
             × [γ ∇_w max_{a'} q̂(s', a'; w) − ∇_w q̂(s, a; w)]
```

The Q-learning update omits `γ ∇_w max_{a'} q̂(s', a'; w)` — the gradient of the target term. It treats the target as constant and differentiates only `q̂(s, a; w)`. The update is therefore a **semi-gradient** step, not true SGD on `L(w)`.

### Is frozen-target Q-learning SGD on L⁻(w)?

**Yes**, up to the constant factor of 2 from differentiating a squared loss.

When `w⁻` is fixed, the target `y = r + γ max_{a'} q̂(s', a'; w⁻)` does not depend on `w`. The gradient of:

```
L⁻(w) = E[(q̂(s, a; w) − y)²]
```

is:

```
∇_w L⁻(w) = E[2 (q̂(s, a; w) − y) × ∇_w q̂(s, a; w)]
```

The only `w`-dependent term is `q̂(s, a; w)` — no missing terms. The stochastic approximation using a single transition gives:

```
Δw ∝ −(q̂(s, a; w) − y) × ∇_w q̂(s, a; w)
```

which is exactly the frozen-target update. The factor of 2 is absorbed into the learning rate. The frozen-target update is therefore a valid instance of **SGD on `L⁻(w)`**.

---

## Random Initial State

pyRDDLGym 2.5 does not expose a `set_state()` method. After the standard `env.reset()` call, the implementation overwrites the simulator's internal variable table:

```python
env.sampler.subs[k] = sampled_value
env.sampler.state[k] = sampled_value
```

State values are sampled uniformly from `[−0.05, 0.05]` for all four variables. This range matches OpenAI Gym CartPole-v1 defaults and is well within the physical limits. The same function is called at the start of every training and evaluation episode.

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Seed | 42 |
| State dimension | 4 |
| Action dimension | 3 |
| Hidden layer width | 64 units (×2 layers) |
| Discount factor γ | 0.99 |
| Learning rate | 1e-3 |
| Optimizer | Adam |
| Loss function | Huber (SmoothL1) |
| Gradient clip norm | 10.0 |
| Batch size | 64 |
| Replay buffer capacity | 10,000 |
| Min replay size | 200 |
| Learning frequency | Every 1 environment step |
| Target update frequency C | Every 100 gradient updates |
| ε start | 1.0 |
| ε end | 0.05 |
| ε decay episodes | 4,000 |
| Training episodes | 10,000 per environment |
| Eval every N episodes | 10 |
| Eval episodes per checkpoint | 10 |
| Total evaluation checkpoints | 1,000 |
| Episode horizon | 200 steps |
