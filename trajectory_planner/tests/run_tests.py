"""Run every test_* function without needing pytest.

From the AI360 repository root:   python -m trajectory_planner.tests.run_tests
(The same files also work with `pytest trajectory_planner/tests` if pytest is installed.)
"""
import importlib
import time
import traceback

MODULES = [
    "trajectory_planner.tests.test_trajectory_prior",
    "trajectory_planner.tests.test_diffusion_score",
    "trajectory_planner.tests.test_guidance_sampler",
]


def main():
    passed, failed = 0, 0
    for name in MODULES:
        mod = importlib.import_module(name)
        for fn_name in sorted(n for n in dir(mod) if n.startswith("test_")):
            t0 = time.time()
            try:
                getattr(mod, fn_name)()
                passed += 1
                print(f"PASS  {fn_name}  ({time.time() - t0:.1f}s)")
            except Exception:
                failed += 1
                print(f"FAIL  {fn_name}")
                traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
