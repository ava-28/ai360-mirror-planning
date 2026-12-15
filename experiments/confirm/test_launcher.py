# Safety, failure-handling, provenance and analysis tests for the prepared confirmatory infrastructure (revised after
# independent review 4). Everything runs in temporary folders; no confirmatory scene, logit or output is created and
# the launcher is never started in confirm mode.
import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.confirm import analyze, launcher, prepare

REAL = Path(__file__).resolve().parents[2]
CFG = {"methods": ["B1", "M2A@0.5", "B3A@0.5"], "lam": 1.0, "temperature": 1.0, "decoupled_shift": 0.0,
       "steps": 1, "samples": 16}
META = {"mirror": None, "camera": {}}


# ---------------------------------------------------------------- refusal without freeze / approval
def test_confirm_mode_refuses_without_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="not frozen"):
        launcher.load_config(argparse.Namespace(mode="confirm"))


def test_confirm_mode_refuses_without_approval(tmp_path, monkeypatch):
    fz = tmp_path / "results/confirm_freeze"
    fz.mkdir(parents=True)
    for n in ("design.json", "inputs.json", "logits.json"):
        (fz / n).write_text(json.dumps({"approved_by_user": False}))
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="approval"):
        launcher.load_config(argparse.Namespace(mode="confirm"))


def test_design_freeze_requires_approval_and_precedes_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "FREEZE", tmp_path / "freeze")
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    a = argparse.Namespace(i_have_written_user_approval=None, margin_m=None, path_bound_m=5.0, safety_weight=0.8,
                           n=4000, free=200, detector_threads=6)
    with pytest.raises(SystemExit, match="approval"):
        prepare.cmd_freeze_design(a)
    (tmp_path / "data/metadata").mkdir(parents=True)
    (tmp_path / "data/metadata/confirm.jsonl").write_text("")
    a.i_have_written_user_approval = "test"
    with pytest.raises(SystemExit, match="precede generation"):
        prepare.cmd_freeze_design(a)


def test_selection_rule_on_existing_test_metadata():
    # selection uses metadata only: first n eligible mirror scenes and first m mirror-free scenes in seed order
    rows = [json.loads(l) for l in open(REAL / "data/metadata/test.jsonl")]
    rows = [dict(r, seed=40000 + i, scene_id=f"confirm_{40000 + i:06d}") for i, r in enumerate(rows)]
    from experiments.confirm.core import goal_blocked
    split = [r["scene_id"] for r in rows]
    mirror, free, blocked = prepare.select_scenes(list(reversed(rows)), 50, 10, [40000, 40000 + len(rows)], split)
    elig = [r["scene_id"] for r in rows if r["mirror"] is not None and not goal_blocked(r)]
    assert mirror == elig[:50] and free == [r["scene_id"] for r in rows if r["mirror"] is None][:10]
    assert blocked == sum(1 for r in rows if r["mirror"] is not None and goal_blocked(r)
                          and r["seed"] <= int(mirror[-1].split("_")[-1]))


# ---------------------------------------------------------------- terminal records, retries, no overwrite, lock
def fake_planner(fail):
    """fail: {method: number of initial calls that raise}."""
    calls = {}

    def plan(meta, raw, seed, methods, *a):
        (m,) = methods
        calls[m] = calls.get(m, 0) + 1
        if calls[m] <= fail.get(m, 0):
            raise RuntimeError(f"boom {m}")
        n = 16
        return {m: {"tau": np.zeros((n, 3, 2), np.float32), "collided": np.zeros(n, bool), "clearance": np.ones(n),
                    "path_length": np.full(n, 4.5), "mode": np.zeros(n, int), "wide": np.zeros(n, bool),
                    "lam_used": 1.0, "info": {}}}, False
    return plan, calls


def test_method_failure_is_terminal_and_keeps_other_methods():
    plan, calls = fake_planner({"M2A@0.5": 5, "B3A@0.5": 1})
    arr = launcher.plan_record(3, "s3", "h", META, lambda: np.zeros((2, 2)), CFG, planner=plan)
    assert str(arr["M2A@0.5/status"]) == "failed" and int(arr["M2A@0.5/attempts"]) == 2
    assert "M2A@0.5/tau" not in arr and "boom" in str(arr["M2A@0.5/error"])
    assert str(arr["B3A@0.5/status"]) == "ok" and int(arr["B3A@0.5/attempts"]) == 2      # retry succeeded
    assert str(arr["B1/status"]) == "ok" and int(arr["B1/attempts"]) == 1
    assert calls["M2A@0.5"] == 2 and int(arr["seed"]) == 3


def test_publish_never_overwrites_and_terminal_failures_are_not_replanned(tmp_path):
    plan, _ = fake_planner({"M2A@0.5": 5})
    arr = launcher.plan_record(0, "s0", "h", META, lambda: np.zeros((2, 2)), CFG, planner=plan)
    f = launcher.record_path(tmp_path, 0, "s0")
    assert launcher.publish(f, arr) is True
    before = f.read_bytes()
    plan2, _ = fake_planner({})
    assert launcher.publish(f, launcher.plan_record(0, "s0", "h", META, lambda: 0, CFG, planner=plan2)) is False
    assert f.read_bytes() == before and not list(tmp_path.glob("*.tmp*"))
    assert launcher.has_terminal_record(f, "h") is True          # a failed method still counts as terminal
    with pytest.raises(SystemExit, match="another configuration"):
        launcher.has_terminal_record(f, "other")


def test_lock_is_exclusive_and_released(tmp_path):
    l1 = launcher.acquire_lock(tmp_path)
    with pytest.raises(SystemExit, match="lock"):
        launcher.acquire_lock(tmp_path)
    l1.close()
    launcher.acquire_lock(tmp_path).close()                      # released (also by the OS if the process dies)


# logit provenance, batch integrity and the confirm-mode chain: test_e2e_confirm.py


# ---------------------------------------------------------------- analysis: imputation, tipping point, reporting
def rec(a, b):
    return {"M2A@0.5": a, "B3A@0.5": b, "M2D@0.05": (0.1, 4.5), "B3D@0.05": (0.1, 4.5), "B1": (0.2, 4.4)}


def test_path_imputation_is_adverse_for_every_failure_pattern():
    recs = [rec(None, (0.2, 4.5)), rec((0.2, 4.5), None), rec(None, None), rec((0.1, 4.6), (0.3, 4.5))]
    dC, dE, failed = analyze.contrast(recs, "M2A@0.5", "B3A@0.5", 5.0)
    assert list(dE[:3]) == [5.0, 5.0, 5.0] and dE[3] == pytest.approx(0.1)
    assert list(dC[:3]) == pytest.approx([0.8, 0.2, 1.0]) and list(failed) == [True, True, True, False]


def test_reviewer_counterexample_failed_comparator_cannot_create_ni():
    # complete outcomes: collision -1 on every scene, path cost +10 cm (> 5 cm margin); 10% of B records fail
    n = 3000
    recs = [rec((0.0, 4.6), None if k % 10 == 0 else (1.0, 4.5)) for k in range(n)]
    out = analyze.decide(recs, dict(analyze.DEFAULT, margin_m=0.05))   # NI code path (not in the final design)
    assert out["tests"]["B_NI"]["reject"] is False and out["claims"]["B_path_superiority_clipped"] is False
    assert out["claims"]["A_collision_superiority"] is True          # revised design: safety does not need path
    assert out["claims"]["joint_safety_and_efficiency"] is False
    fav = analyze.decide(recs, dict(analyze.DEFAULT, margin_m=0.05), favourable=True)   # old wrong direction passes
    assert fav["tests"]["B_NI"]["reject"] is True


def test_tipping_point_reverses_exactly_at_k():
    cfg = dict(analyze.DEFAULT)
    x = np.full(2000, -0.02)
    x[::10] = 0.05
    k = analyze.tipping_point(x, 1.0, 0.0, cfg["alpha"], cfg["lams"])
    order = np.argsort(x)
    y = x.copy(); y[order[:k]] = 1.0
    z = x.copy(); z[order[:k - 1]] = 1.0
    assert not analyze.L.bounded_mean_reject(y, 1.0, 0.0, cfg["alpha"], cfg["lams"])
    assert analyze.L.bounded_mean_reject(z, 1.0, 0.0, cfg["alpha"], cfg["lams"])


def test_analysis_reports_clipped_estimand_and_identity():
    rng = np.random.default_rng(0)
    recs = [{m: (float(rng.integers(0, 2)), 4.5 + rng.normal(0, 0.1)) for m in
             ["B1", "M2A@0.5", "B3A@0.5", "M2D@0.05", "B3D@0.05"]} for _ in range(300)]
    recs[0]["M2A@0.5"] = (0.0, 12.0)                              # extreme path: clipped at 5 m in the estimand
    res = analyze.analyze(recs, ["B1", "M2A@0.5", "B3A@0.5", "M2D@0.05", "B3D@0.05"],
                          dict(analyze.DEFAULT, n_boot=200))
    assert res["H1"]["describe_E_clipped"]["mean"] < res["H1"]["describe_E_ordinary_complete_case"]["mean"]
    assert res["tests"]["B"]["n_clipped_observed"] == 1
    assert res["sensitivity"]["interaction_identity_common_set"]["max_abs_difference"] < 1e-12


def test_interaction_imputation_is_adverse_for_each_method():
    # I = (B3D - B3A) - (M2D - M2A); H3 claims I > 0, so every failure must push I to its smallest possible value
    full = {"B1": (0.5, 4.5), "M2A@0.5": (0.5, 4.5), "B3A@0.5": (0.5, 4.5), "M2D@0.05": (0.5, 4.5),
            "B3D@0.05": (0.5, 4.5)}
    base = analyze.interaction([full])[0]
    for m, sgn in analyze.H3_ROLES.items():
        r = dict(full, **{m: None})
        got = analyze.interaction([r])[0]
        assert got == pytest.approx(base - 0.5)                  # worst case: contribution sgn * c at its minimum
        for c in (0.0, 1.0):                                     # no observable value would give a smaller I
            assert got <= analyze.interaction([dict(full, **{m: (c, 4.5)})])[0] + 1e-12
    allf = {k: None for k in full}
    assert analyze.interaction([allf])[0] == -2.0                # all four failed -> lower bound of I


# ---------------------------------------------------------------- review 6: descriptive outputs with known values
def _arr(coll, path, wide=None, lam=1.0):
    coll = np.array(coll, dtype=bool)
    path = np.array(path, dtype=float)
    return {"collided": coll, "path_length": path, "wide": np.array(wide if wide else [False] * len(coll)),
            "clearance": np.ones(len(coll)), "mode": np.zeros(len(coll), int), "lam_used": lam, "n_cells": 0}


def _known_fixture():
    """4 eligible scenes (positions 0, 1 floor; 2, 3 raised), 2 mirror-free (4, 5); 4 trajectories per method.
    Every expected value in the test below is computed by hand from these numbers."""
    F, T = False, True
    recs = {}
    for p in range(6):
        a = {"B1": _arr([F] * 4, [4.0] * 4, lam=0.0),
             "M2A@0.5": _arr([F] * 4, [4.0] * 4, lam=1.0 if p in (0, 1, 4) else 0.0),
             "B3A@0.5": _arr([F] * 4, [4.5] * 4),
             "M2D@0.05": _arr([F] * 4, [4.5] * 4),
             "B3D@0.05": _arr([F] * 4, [4.5] * 4)}
        recs[p] = {"scene": f"s{p}", "position": p, "arrays": a}
    recs[0]["arrays"]["M2A@0.5"] = _arr([F] * 4, [4.0] * 4, wide=[T, F, F, F])
    recs[1]["arrays"]["M2A@0.5"] = _arr([T, F, F, F], [4.0] * 4)
    recs[3]["arrays"]["M2A@0.5"] = _arr([F] * 4, [4.0, 4.0, 4.0, 8.0], lam=0.0)
    recs[0]["arrays"]["B3A@0.5"] = _arr([T, T, F, F], [4.5] * 4)
    recs[4]["arrays"]["M2A@0.5"] = _arr([F] * 4, [4.2] * 4, lam=1.0)      # detector false positive: detour
    recs[3]["arrays"]["B3D@0.05"] = None                                  # terminal failure
    for r in recs.values():
        for m, a in r["arrays"].items():
            r[m] = None if a is None else (float(a["collided"].mean()), float(a["path_length"].mean()))
    strata = {"0": "floor", "1": "floor", "2": "raised", "3": "raised", "4": None, "5": None}
    return recs, strata


def test_descriptive_outputs_have_known_values():
    recs, strata = _known_fixture()
    methods = ["B1", "M2A@0.5", "B3A@0.5", "M2D@0.05", "B3D@0.05"]
    d = analyze.descriptives(recs, [0, 1, 2, 3], [4, 5], strata, methods,
                             dict(analyze.DEFAULT, signflip_draws=200))
    m = d["methods_eligible"]["M2A@0.5"]
    assert m["collision_rate"] == pytest.approx(0.0625)          # scene rates 0, .25, 0, 0
    assert m["path_mean_m"] == pytest.approx(4.25)               # scene means 4, 4, 4, 5
    assert m["path_p95_trajectory_m"] == pytest.approx(5.0)      # 15 x 4 m and one 8 m: 4 + 0.25 * 4
    assert m["path_p95_scene_mean_m"] == pytest.approx(4.85)     # 4, 4, 4, 5: 4 + 0.85 * 1
    assert m["wide_detour_rate"] == pytest.approx(0.0625)
    assert m["guidance_active_rate"] == pytest.approx(0.5)       # positions 0, 1 active; 2, 3 not
    assert d["methods_eligible"]["B3A@0.5"]["collision_rate"] == pytest.approx(0.125)
    b3d = d["methods_eligible"]["B3D@0.05"]
    assert (b3d["n_scenes_ok"], b3d["n_failed"]) == (3, 1)
    assert d["B1_reference"]["path_mean_m"] == pytest.approx(4.0)
    fl, ra = d["by_stratum"]["floor"], d["by_stratum"]["raised"]
    assert (fl["n"], ra["n"]) == (2, 2)
    assert fl["contrasts"]["H1"]["mean_dC_adverse"] == pytest.approx(-0.125)   # (-0.5 + 0.25) / 2
    assert fl["contrasts"]["H1"]["mean_dE_clipped_adverse"] == pytest.approx(-0.5)
    assert ra["contrasts"]["H1"]["mean_dC_adverse"] == pytest.approx(0.0)
    assert ra["contrasts"]["H1"]["mean_dE_unclipped_complete_case"] == pytest.approx(0.0)   # -0.5 and +0.5
    assert ra["contrasts"]["H2"]["n_failed"] == 1
    assert ra["contrasts"]["H2"]["mean_dC_adverse"] == pytest.approx(0.0)       # failed B3D imputed C = 0; M2D 0
    assert ra["contrasts"]["H2"]["mean_dE_clipped_adverse"] == pytest.approx(2.5)  # 0 and +B = 5 (adverse)
    mf = d["mirror_free"]["methods"]["M2A@0.5"]
    assert mf["false_positive_guidance_rate"] == pytest.approx(0.5) and mf["mean_path_minus_B1_m"] == pytest.approx(0.1)
    q = d["path_difference_distribution"]["H1"]
    assert q["quantiles_m"][0.5] == pytest.approx(-0.5) and q["quantiles_m"][0.75] == pytest.approx(-0.25)
    assert q["max_abs_m"] == pytest.approx(0.5) and q["n"] == 4 and q["n_beyond_bound"] == 0
    oc = d["other_contrasts"]["M2D_vs_M2A"]
    assert oc["collision_complete_case"]["mean"] == pytest.approx(-0.0625)
    assert oc["path_ordinary_complete_case"]["mean"] == pytest.approx(0.25)


# ---------------------------------------------------------------- revised design: separate safety and efficiency claims
def _recs(n, dC_pattern, dE):
    """n scenes; M2A collision per dC_pattern (B3A 0.5), path B3A 4.5 m, M2A 4.5 + dE; H2 methods strong."""
    out = []
    for k in range(n):
        out.append({"M2A@0.5": (0.5 + dC_pattern(k), 4.5 + dE), "B3A@0.5": (0.5, 4.5),
                    "M2D@0.05": (0.0, 4.5), "B3D@0.05": (0.5, 4.5), "B1": (0.6, 4.4)})
    return out


def test_path_claim_does_not_depend_on_the_collision_claim():
    cfg = dict(analyze.DEFAULT, margin_m=None)
    out = analyze.decide(_recs(2000, lambda k: 0.0, -0.10), cfg)        # no collision effect, 10 cm shorter paths
    c = out["claims"]
    assert c["A_collision_superiority"] is False and c["B_path_superiority_clipped"] is True
    assert c["joint_safety_and_efficiency"] is False
    assert out["tests"]["B"]["local_level"] == pytest.approx(0.2 * 0.025)   # rejected at its own initial share


def test_safety_secondaries_do_not_depend_on_the_path_claim():
    cfg = dict(analyze.DEFAULT, margin_m=None)
    out = analyze.decide(_recs(2000, lambda k: -0.3, 0.10), cfg)        # strong collision effect, 10 cm longer
    c = out["claims"]
    assert c["A_collision_superiority"] and c["H2_collision_superiority"] and not c["B_path_superiority_clipped"]
    assert out["tests"]["H2"]["local_level"] == pytest.approx(0.8 * 0.025)  # A's share passed on to H2


def test_joint_claim_requires_both_and_recycles_alpha():
    cfg = dict(analyze.DEFAULT, margin_m=None)
    out = analyze.decide(_recs(2000, lambda k: -0.3, -0.10), cfg)
    assert out["claims"]["joint_safety_and_efficiency"] is True
    assert out["tests"]["B"]["local_level"] in (pytest.approx(0.005), pytest.approx(0.025))


def test_ni_is_nested_in_path_superiority():
    cfg = dict(analyze.DEFAULT, margin_m=0.05)
    out = analyze.decide(_recs(2000, lambda k: 0.0, 0.02), cfg)         # +2 cm: not superior, within 5 cm
    assert out["claims"]["B_path_superiority_clipped"] is False and out["claims"]["B_NI_clipped"] is True
    assert out["tests"]["B_NI"]["level"] == pytest.approx(0.2 * 0.025)  # A not rejected: B keeps its own share
    sup = analyze.decide(_recs(2000, lambda k: 0.0, -0.10), cfg)
    assert sup["claims"]["B_NI_clipped"] is True                         # implied by superiority


# ---------------------------------------------------------------- review 6, optional 1: generator determinism check
class _StubGen:
    """Deterministic stand-in for generate_dataset (sample_scene, render_scene, round_floats)."""
    def sample_scene(self, seed, palettes, cfg):
        return f"xml{seed}", {"seed": seed, "mirror": {"bottom_z": 0.0, "w": seed / 7.0}}

    def render_scene(self, xml, size):
        k = int(xml[3:])
        rgb = np.full((size, size, 3), k % 256, np.uint8)
        mask = np.zeros((size, size), bool)
        mask[0, : k % 3] = True
        return rgb, mask

    def round_floats(self, x):
        if isinstance(x, float):
            return round(x, 4)
        if isinstance(x, dict):
            return {k: self.round_floats(v) for k, v in x.items()}
        return x


def _stored(gen, cfg, n):
    from experiments.confirm.benchmark import json as _json
    lines, rgbs = [], []
    for i in range(n):
        seed = cfg["splits"]["test"]["first_seed"] + i
        xml, meta = gen.sample_scene(seed, "seen", cfg)
        rgb, mask = gen.render_scene(xml, cfg["image_size"])
        meta.update({"scene_id": f"test_{seed:06d}", "split": "test", "mirror_pixels": int(mask.sum()),
                     "mirror_visible": bool(mask.any())})
        lines.append(_json.dumps(gen.round_floats(meta)) + "\n")
        rgbs.append(rgb)
    return lines, rgbs


def test_regeneration_check_compares_images_and_metadata_bytes():
    from experiments.confirm.benchmark import regeneration_check
    gen, cfg = _StubGen(), {"image_size": 4, "splits": {"test": {"first_seed": 20000, "palettes": "seen"}}}
    lines, rgbs = _stored(gen, cfg, 5)
    ok = regeneration_check(gen, cfg, "test", 5, lines, lambda i: rgbs[i])
    assert ok["passed"] and ok["identical_rgb"] == 5 and ok["identical_metadata_bytes"] == 5
    bad_meta = list(lines)
    bad_meta[2] = bad_meta[2].replace('"w": ', '"w": 1') # one metadata value differs, image identical
    r = regeneration_check(gen, cfg, "test", 5, bad_meta, lambda i: rgbs[i])
    assert not r["passed"] and r["identical_rgb"] == 5 and r["identical_metadata_bytes"] == 4
    bad_rgb = [x.copy() for x in rgbs]
    bad_rgb[1][0, 0, 0] ^= 1
    r = regeneration_check(gen, cfg, "test", 5, lines, lambda i: bad_rgb[i])
    assert not r["passed"] and r["identical_rgb"] == 4 and r["identical_metadata_bytes"] == 5
    spaced = [l.replace(", ", ",  ", 1) for l in lines]                    # same JSON value, different bytes
    assert not regeneration_check(gen, cfg, "test", 5, spaced, lambda i: rgbs[i])["passed"]


# ---------------------------------------------------------------- final configuration (PI decisions, before review 8)
def test_final_configuration_graph_and_thresholds():
    g = prepare.multiplicity_graph(0.8)
    assert g["weights"] == {"A": 0.8, "B": 0.2, "H2": 0.0, "H3": 0.0}
    assert g["transitions"] == {"A": {"H2": 1.0}, "H2": {"H3": 1.0}, "H3": {"B": 1.0}, "B": {"A": 1.0}}
    assert analyze.DEFAULT["margin_m"] is None and analyze.DEFAULT["path_bound_m"] == 5.0
    out = analyze.decide(_recs(2000, lambda k: -0.3, 0.10), dict(analyze.DEFAULT))
    assert "B_NI" not in out["tests"] and out["claims"]["B_NI_clipped"] is None   # no NI hypothesis
    t = out["tests"]
    assert t["A"]["initial_level"] == pytest.approx(0.02) and t["B"]["initial_level"] == pytest.approx(0.005)
    assert t["H2"]["initial_level"] == 0.0 and t["H3"]["initial_level"] == 0.0
    # A, H2, H3 rejected; B not: B's final level is 0.025 after the whole safety chain (transfer H3 -> B)
    assert out["claims"]["A_collision_superiority"] and not out["claims"]["B_path_superiority_clipped"]
    assert t["B"]["local_level"] == pytest.approx(0.025) and t["B"]["threshold_e"] == pytest.approx(40.0)
    assert t["A"]["threshold_e"] == pytest.approx(50.0)                  # rejected at 0.02


def test_recycling_can_change_a_decision_as_documented():
    # protocol section 9: decisions are not statistically independent (review 7, finding 1)
    g = prepare.multiplicity_graph(0.8)
    le = lambda p: -np.log(p)
    run = lambda pa, pb, p2, p3: analyze.L.graph_procedure({"A": le(pa), "B": le(pb), "H2": le(p2), "H3": le(p3)},
                                                           g["weights"], g["transitions"], 0.025)[0]
    assert run(0.022, 0.5, 0.5, 0.5) == set() and run(0.022, 0.001, 0.5, 0.5) == {"A", "B"}
    assert run(0.5, 0.010, 0.001, 0.001) == set() and run(0.001, 0.010, 0.001, 0.001) == {"A", "B", "H2", "H3"}
    assert run(0.019, 0.004, 0.5, 0.5) == {"A", "B"}                     # each at its own initial level
