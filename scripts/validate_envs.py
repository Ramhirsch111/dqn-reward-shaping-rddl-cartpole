"""
Environment validation script.

Loads both CartPole environment variants, verifies that all three actions
execute without error, and checks reward behavior for each variant.

Usage:
    python scripts/validate_envs.py
    # or from project root after pip install -e .:
    python -m dqn_rddl_cartpole.main --sanity-check
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import pyRDDLGym

# Project root is one level up from this script
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ENVS = [
    {
        "label": "Baseline reward (do-nothing)",
        "domain": os.path.join(BASE, "rddl", "baseline", "domain.rddl"),
        "instance": os.path.join(BASE, "rddl", "baseline", "instance.rddl"),
        "shaped": False,
    },
    {
        "label": "Shaped reward (do-nothing)",
        "domain": os.path.join(BASE, "rddl", "shaped", "domain.rddl"),
        "instance": os.path.join(BASE, "rddl", "shaped", "instance.rddl"),
        "shaped": True,
    },
]

ACTION_LEFT    = {"force-side": 0}
ACTION_RIGHT   = {"force-side": 1}
ACTION_NOTHING = {"force-side": 2}


def check_env(cfg: dict) -> bool:
    label = cfg["label"]
    print(f"\n{'='*60}")
    print(f"  Environment: {label}")
    print(f"{'='*60}")

    # 1. Load / compile
    print("[1] Loading domain and instance ... ", end="", flush=True)
    env = pyRDDLGym.RDDLEnv(
        domain=cfg["domain"],
        instance=cfg["instance"],
        enforce_action_constraints=True,
    )
    print("OK")

    # 2. Reset
    print("[2] Resetting environment ... ", end="", flush=True)
    state, info = env.reset()
    print("OK")
    print(f"    Initial state: {state}")

    # 3. All three actions
    for action_id, action, name in [
        (1, ACTION_RIGHT, "push-right"),
        (0, ACTION_LEFT,  "push-left"),
        (2, ACTION_NOTHING, "do-nothing"),
    ]:
        env.reset()
        print(f"[3/{action_id}] Step with {name} (force-side={action_id}) ... ", end="", flush=True)
        s, r, term, trunc, _ = env.step(action)
        for k, v in s.items():
            if not np.isfinite(v):
                raise ValueError(f"Non-finite state after {name}: {k}={v}")
        print(f"reward={r:.4f}  terminated={term}")

    # 4. Run 10-step do-nothing episode and check state validity
    env.reset()
    print("[4] Running 10-step episode with do-nothing:")
    rewards = []
    for step in range(10):
        s, r, done, trunc, _ = env.step(ACTION_NOTHING)
        rewards.append(r)
        for k, v in s.items():
            if not np.isfinite(v):
                raise ValueError(f"Non-finite state at step {step}: {k}={v}")
        if done or trunc:
            print(f"    Episode ended at step {step + 1}")
            break
    print(f"    Rewards: {[round(r, 4) for r in rewards]}")

    # 5. Reward-specific check
    if cfg["shaped"]:
        # From the instance init-state [pos=0, vel=0, ang-pos=0.1, ang-vel=0]:
        # expected reward ≈ -(0^2) - (0^2) - (0.1^2) - (0^2) - 0.1*(0/10)^2 = -0.01
        env.reset()
        _, r_first, _, _, _ = env.step(ACTION_NOTHING)
        print(f"[5] Shaped reward at first step: {r_first:.6f}  (expected ~-0.01)")
        assert r_first < 0, f"Shaped reward should be negative, got {r_first}"
        print("    Shaped reward is negative as expected.")
    else:
        env.reset()
        _, r_orig, done_orig, _, _ = env.step(ACTION_NOTHING)
        print(f"[5] Baseline reward at first step: {r_orig}  (expected 1.0 if not terminated)")
        if not done_orig:
            assert abs(r_orig - 1.0) < 1e-9, f"Baseline reward should be 1.0, got {r_orig}"
            print("    Baseline reward check passed.")

    env.close()
    print(f"\n  >>> {label}: ALL CHECKS PASSED <<<")
    return True


def main() -> None:
    passed = 0
    for cfg in ENVS:
        try:
            check_env(cfg)
            passed += 1
        except Exception:
            print(f"\n  !!! FAILED: {cfg['label']} !!!")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"Summary: {passed}/{len(ENVS)} environments passed.")
    print(f"{'='*60}")
    sys.exit(0 if passed == len(ENVS) else 1)


if __name__ == "__main__":
    main()
