# Results

## Experimental Setup

Each environment variant was trained for **10,000 completed episodes**. An evaluation checkpoint was recorded after every 10 completed training episodes, producing **1,000 checkpoints** per environment. Each checkpoint ran 10 pure-exploitation episodes (`Explore=False`). Seed = 42.

---

## Plots

**Baseline reward learning curve:**

![Baseline reward](../results/plots/original_reward_plot.png)

**Shaped reward learning curve:**

![Shaped reward](../results/plots/shaped_reward_plot.png)

**Comparison (dual Y-axis — reward scales are incompatible):**

![Comparison](../results/plots/comparison_plot.png)

---

## Convergence Analysis

> **Important:** The two reward scales are incompatible. The baseline reward accumulates +1 per step (range 1–200), while the shaped reward accumulates quadratic penalties (roughly −320 to 0). Do not compare raw values across environments.

### Baseline reward

**Training summary:** 10,000 episodes, ~170,000 total env steps.

The baseline agent exhibits a characteristic three-phase trajectory:

**Phase 1 — Rapid learning (episodes 1–500):** Mean evaluation reward rises sharply from ~11 at episode 10 to a peak of 200 ± 0 near episode 430. The agent learns to balance the pole almost perfectly within the first ~450 training episodes.

**Phase 2 — Catastrophic forgetting (episodes 500–2000):** The policy collapses and oscillates between ~20 and ~190. Brief recoveries to near-200 occur around episodes 1020 and 1520, showing the agent is capable of the optimal policy but cannot maintain it stably.

**Phase 3 — Terminal degradation (episodes 2000–10000):** Evaluation reward collapses to ~10–12 and stays there for the remaining 7,000 episodes. The low variance in this phase indicates the policy is consistently poor.

**Root cause:** As the replay buffer fills with poor transitions from later episodes, Q-value estimates degrade. Once epsilon reaches 0.05 at episode 4,000, exploration is insufficient to re-discover the good policy.

### Shaped reward

**Training summary:** 10,000 episodes, ~340,000 total env steps (2× more steps per episode on average).

**Phase 1 — Early stability (episodes 1–200):** Mean evaluation reward is approximately −4 to −8. The best performance the agent achieves.

**Phase 2 — Reward spike (episodes 200–460):** Reward deteriorates dramatically, reaching ~−319 at episode 410. The agent learned to keep the episode going for the full 200-step horizon while remaining in a poor state, producing a large accumulated penalty. The shaped reward does not distinguish "long survival in a bad state" from "good performance."

**Phase 3 — Partial recovery (episodes 460–10000):** Reward partially recovers to approximately −25 to −40 and stays there. The agent settles into a local optimum: brief but consistent episodes with moderate state deviations.

**Shaped reward note:** The force-penalty term may encourage the "do nothing" action (zero force penalty), preventing the agent from correcting perturbations. The result is a policy that allows drift rather than actively balancing.

---

## Comparison Summary

| Metric | Baseline reward | Shaped reward |
|---|---|---|
| Peak evaluation reward | +200 (ep. ~430) | ~−4 (ep. ~100–150) |
| Final mean reward | +10.7 | −32.9 |
| Total env steps | ~170,000 | ~340,000 |
| Catastrophic forgetting | Yes, severe after ep. ~3000 | Yes, brief spike ep. 300–450 |
| Variance (late training) | Low (consistently poor) | Moderate (±4–8) |

Neither agent achieves stable long-run convergence within 10,000 training episodes under these hyperparameters. The baseline agent achieves better peak performance but experiences catastrophic forgetting. The shaped agent maintains more consistent behavior but never reaches good absolute performance.

---

## Limitations

1. **No convergence stability.** 10,000 episodes is insufficient for stable long-run performance under these hyperparameters. Longer training or a larger replay buffer would help.

2. **pyRDDLGym state injection workaround.** Random initial states are injected via direct manipulation of the simulator's internal variable table (`env.sampler.subs`), which is not a public API. This is stable under pyRDDLGym 2.5 but may break in future versions.

3. **Shaped reward calibration.** The shaped reward does not properly account for episode length as a survival signal. An agent that survives longer but in a poor state accumulates a larger negative reward than one that fails quickly — the opposite of what is intended in CartPole. Potential-based reward shaping with a proper potential function would be more principled.

4. **Single seed.** Results are from a single random seed (42). Performance variability across seeds is not characterized.

5. **No hyperparameter tuning.** The hyperparameters listed in `docs/method.md` were not systematically tuned. The degradation behavior could likely be mitigated with a larger buffer, lower target update frequency, or a step-based rather than episode-based epsilon schedule.
