"""
Environment utilities: loading, observation parsing, action mapping,
and random feasible state initialization.

Action mapping (same for both environment versions):
    0  ->  force-side = 0  (push left,   force = -FORCE_MAG)
    1  ->  force-side = 1  (push right,  force = +FORCE_MAG)
    2  ->  force-side = 2  (do nothing,  force =  0)

pyRDDLGym 2.5 does not expose a set_state() method. After a standard env.reset()
call, we overwrite env.sampler.subs and env.sampler.state with uniformly sampled
values, effectively starting the episode from a random feasible initial state.
Ranges match OpenAI Gym CartPole-v1 defaults: Uniform[-0.05, 0.05] per variable,
well within the physical limits (|pos| ≤ 2.4, |ang-pos| ≤ 0.2094 rad).
"""
import warnings
from typing import Dict, List

import numpy as np
import pyRDDLGym

warnings.filterwarnings("ignore")

# Canonical ordering of state variables in the observation vector
STATE_KEYS: List[str] = ["pos", "ang-pos", "vel", "ang-vel"]
STATE_DIM: int = len(STATE_KEYS)

# Number of discrete actions
ACTION_DIM: int = 3

ACTION_NAMES: Dict[int, str] = {0: "push_left", 1: "push_right", 2: "do_nothing"}

# Uniform sampling ranges for random feasible initial states
_INIT_RANGES: Dict[str, tuple] = {
    "pos":     (-0.05, 0.05),
    "ang-pos": (-0.05, 0.05),
    "vel":     (-0.05, 0.05),
    "ang-vel": (-0.05, 0.05),
}


# ---------------------------------------------------------------------------
# Environment construction
# ---------------------------------------------------------------------------

def make_env(domain: str, instance: str) -> pyRDDLGym.RDDLEnv:
    """Compile and return a pyRDDLGym environment."""
    return pyRDDLGym.RDDLEnv(
        domain=domain,
        instance=instance,
        enforce_action_constraints=True,
    )


# ---------------------------------------------------------------------------
# Observation / action conversion
# ---------------------------------------------------------------------------

def obs_to_array(obs: Dict[str, float]) -> np.ndarray:
    """
    Convert a pyRDDLGym observation dict to a float32 numpy array in
    canonical state-key order: [pos, ang-pos, vel, ang-vel].
    """
    return np.array([float(obs[k]) for k in STATE_KEYS], dtype=np.float32)


def action_to_rddl(action_id: int) -> Dict[str, int]:
    """Convert an integer DQN action ID to the pyRDDLGym action dict."""
    return {"force-side": int(action_id)}


# ---------------------------------------------------------------------------
# Random feasible initial state
# ---------------------------------------------------------------------------

def reset_random_feasible_state(
    env: pyRDDLGym.RDDLEnv,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Reset the environment and inject a random feasible initial state.

    Implementation note:
        pyRDDLGym 2.5 does not provide a direct set_state() API.  After the
        standard env.reset() (which restores the instance's init-state), we
        overwrite env.sampler.subs and env.sampler.state with uniformly sampled
        values within safe feasibility bounds.

    Returns:
        Float32 numpy array [pos, ang-pos, vel, ang-vel] of the initial state.
    """
    env.reset()

    new_state = {
        k: np.float64(rng.uniform(lo, hi))
        for k, (lo, hi) in _INIT_RANGES.items()
    }

    for k, v in new_state.items():
        env.sampler.subs[k] = v
    env.sampler.state = new_state.copy()

    return obs_to_array(new_state)


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

def run_action_sanity_check(domain: str, instance: str) -> None:
    """
    Load the environment and verify all three actions execute without error.
    Raises AssertionError on failure.
    """
    env = make_env(domain, instance)

    for action_id in range(ACTION_DIM):
        env.reset()
        obs, reward, terminated, truncated, _ = env.step(action_to_rddl(action_id))
        arr = obs_to_array(obs)
        assert np.all(np.isfinite(arr)), f"Non-finite state after action {action_id}"
        assert np.isfinite(reward), f"Non-finite reward after action {action_id}"
        print(
            f"  action {action_id} ({ACTION_NAMES[action_id]:12s}): "
            f"reward={reward:.4f}  terminated={terminated}"
        )

    env.close()
    print("  All action checks passed.\n")
