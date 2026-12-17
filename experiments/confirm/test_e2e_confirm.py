# End-to-end regression tests of the confirm-mode path on a SYNTHETIC fixture (review 5 fixes).
# The fixture is a temporary folder that contains copies of the real code, the held-out freeze record and the detector
# checkpoint (weights linked, not copied), plus 12 PREVIOUSLY EVALUATED test scenes renamed into the confirm seed
# range (metadata rows, PNG images). Detector logits are the stored float16 logits of those test scenes (no detector
# is run). No confirmatory scene exists or is created; nothing is written outside the temporary folder.
#   python -m pytest experiments/confirm/test_e2e_confirm.py -q        (about 1 minute: plans 4 scenes)
import argparse
import contextlib
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.confirm import analyze, audit, core, launcher, prepare
from experiments.confirm import private_artifacts

REAL = Path(__file__).resolve().parents[2]
# Private artifacts the synthetic fixture copies or links (see experiments/confirm/private_artifacts.py).
PRIVATE = private_artifacts.check(["results/heldout_freeze/frozen.json",
                                   "outputs/heldout_seed0/noise_0.05/test_logits.npy",
                                   "outputs/heldout_seed0/noise_0.05/test_ids.txt"],
                                  "this end-to-end test")
needs_private = pytest.mark.skipif(PRIVATE.skip, reason=PRIVATE.reason)
N_MIRROR, N_FREE = 3, 1
CHECKPOINT = "checkpoints/segformer_seed0/best"


@contextlib.contextmanager
def at(root):
    """Point every module at the fixture root."""
    root = Path(root)
    saved = (launcher.ROOT, prepare.ROOT, prepare.FREEZE, prepare.LOGITS, analyze.ROOT)
    launcher.ROOT = prepare.ROOT = analyze.ROOT = root
    prepare.FREEZE = root / "results/confirm_freeze"
    prepare.LOGITS = root / "outputs/confirm_seed0/noise_0.05"
    try:
        yield root
    finally:
        launcher.ROOT, prepare.ROOT, prepare.FREEZE, prepare.LOGITS, analyze.ROOT = saved


def img_key(arr):
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


def make_root(base):
    """Code, freeze record, checkpoint and 12 renamed test scenes; stops before the design freeze."""
    root = Path(base)
    for p in prepare.DESIGN_CODE + ["configs/dataset_v1.json", "results/heldout_freeze/frozen.json"]:
        if (REAL / p).exists():
            (root / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REAL / p, root / p)
    ck = root / CHECKPOINT
    ck.mkdir(parents=True)
    for f in (REAL / CHECKPOINT).iterdir():
        if f.name == "model.safetensors":
            os.symlink(f, ck / f.name)
        else:
            shutil.copy(f, ck / f.name)
    return root


def generate(root, extra_rows=()):
    """Stand-in for scene generation: 12 test scenes renamed confirm_040000 ... in their original order."""
    ids = (REAL / "outputs/heldout_seed0/noise_0.05/test_ids.txt").read_text().split()
    have = set(ids)
    allr = [r for r in map(json.loads, open(REAL / "data/metadata/test.jsonl")) if r["scene_id"] in have]
    elig = [r for r in allr if r["mirror"] is not None and not core.goal_blocked(r)][:5]
    blocked = [r for r in allr if r["mirror"] is not None and core.goal_blocked(r)][:1]
    free = [r for r in allr if r["mirror"] is None][:6]
    rows = sorted(elig + blocked + free, key=lambda r: int(r["seed"]))     # 12 scenes incl. one goal-blocked mirror
    (root / "data/metadata").mkdir(parents=True, exist_ok=True)
    (root / "data/splits").mkdir(parents=True, exist_ok=True)
    (root / "data/rgb/confirm").mkdir(parents=True, exist_ok=True)
    stored = np.load(REAL / "outputs/heldout_seed0/noise_0.05/test_logits.npy", mmap_mode="r")
    lookup, out_rows = {}, []
    for i, r in enumerate(rows):
        old = r["scene_id"]
        new = dict(r, seed=40000 + i, scene_id=f"confirm_{40000 + i:06d}", split="confirm")
        shutil.copy(REAL / f"data/rgb/test/{old}.png", root / f"data/rgb/confirm/{new['scene_id']}.png")
        arr = np.asarray(Image.open(root / f"data/rgb/confirm/{new['scene_id']}.png"), dtype=np.float32) / 255
        lookup[img_key(arr)] = np.asarray(stored[ids.index(old)], dtype=np.float32)
        out_rows.append(new)
    out_rows += list(extra_rows)
    with open(root / "data/metadata/confirm.jsonl", "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    (root / "data/splits/confirm.txt").write_text("\n".join(r["scene_id"] for r in out_rows) + "\n")
    return lookup


def renamed_rows():
    rows = [json.loads(l) for _, l in zip(range(12), open(REAL / "data/metadata/test.jsonl"))]
    return [dict(r, seed=40000 + i, scene_id=f"confirm_{40000 + i:06d}") for i, r in enumerate(rows)]


def fake_infer(lookup):
    def infer(imgs, seeds):
        return np.stack([lookup[img_key(a)] for a in imgs])
    return infer


N_CAND = 12                    # the fixture's frozen candidate range is 40000-40011 (review 6: a genuinely small range)


def design_args():
    return argparse.Namespace(i_have_written_user_approval="synthetic test fixture", margin_m=None, path_bound_m=5.0,
                              safety_weight=0.8, n=N_MIRROR, free=N_FREE, detector_threads=1)


def config_and_design(root):
    """cmd_config, then shrink the FIXTURE's candidate range to its 12 scenes, then the design freeze."""
    prepare.cmd_config(None)
    cf = root / "configs/confirm_v1.json"
    c = json.loads(cf.read_text())
    c["splits"]["confirm"]["count"] = N_CAND
    cf.write_text(json.dumps(c, indent=2) + "\n")
    prepare.cmd_freeze_design(design_args())


def build_until_inputs(base):
    root = make_root(base)
    with at(root):
        config_and_design(root)
        lookup = generate(root)
        prepare.cmd_scene_list(None)
        prepare.cmd_freeze_inputs(None)
    return root, lookup


ENV = {"fixture": "synthetic"}


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Complete confirm-mode run on the fixture, with one pre-published terminal failure (M2A at position 1)."""
    root, lookup = build_until_inputs(tmp_path_factory.mktemp("e2e"))
    with at(root):
        prepare.cmd_logits(None, infer=fake_infer(lookup), env=ENV)
        cfg, scenes_all, positions, meta, logits_dir = launcher.load_config(argparse.Namespace(mode="confirm"))
        out = root / "results/confirm/planning"
        (out / "scenes").mkdir(parents=True)
        cfg_hash, _ = launcher.config_hash(cfg, positions)
        lg = np.load(logits_dir / "confirm_logits.npy")

        def failing(meta_, raw, seed, methods, *a):
            if methods == ["M2A@0.5"]:
                raise RuntimeError("synthetic persistent failure")
            return core.plan_scene(meta_, raw, seed, methods, *a)
        arr = launcher.plan_record(1, scenes_all[1], cfg_hash, meta[scenes_all[1]], lambda: lg[1], cfg, failing)
        assert launcher.publish(launcher.record_path(out / "scenes", 1, scenes_all[1]), arr)
        launcher.run(cfg, scenes_all, positions, meta, logits_dir, out, workers=2)
        aud = audit.audit("confirm", out)
        (out / "audit.json").write_text(json.dumps(aud))
        res = analyze.run_all(out, "audit.json", "confirm", dict(analyze.DEFAULT, n_boot=200, signflip_draws=2000),
                              root / "results/confirm/analysis")
    return {"root": root, "out": out, "aud": aud, "res": res, "cfg": cfg, "positions": positions,
            "scenes": scenes_all, "meta": meta, "logits_dir": logits_dir, "lookup": lookup}


def clone(pipeline, tmp_path):
    dst = tmp_path / "clone"
    shutil.copytree(pipeline["root"], dst, symlinks=True)
    return dst


# ---------------------------------------------------------------- the happy path, failures, descriptives, restart
@needs_private
def test_end_to_end_confirm_path(pipeline):
    aud, res = pipeline["aud"], pipeline["res"]
    assert aud["passed"], aud["errors"]
    assert aud["binding"]["mode"] == "confirm" and aud["n_records"] == N_MIRROR + N_FREE
    assert aud["failed_methods_per_method"]["M2A@0.5"] == 1 and res["failed_records_per_method"]["M2A@0.5"] == 1
    assert res["H1"]["n_failed_scenes"] == 1                       # imputed adversely, not dropped
    d = res["descriptives"]
    assert set(d["methods_eligible"]) == set(pipeline["cfg"]["methods"]) and d["B1_reference"]["n_scenes_ok"] == 3
    assert "path_p95_trajectory_m" in d["methods_eligible"]["B1"] and "wide_detour_rate" in d["methods_eligible"]["B1"]
    assert d["mirror_free"]["n"] == N_FREE and "false_positive_guidance_rate" in d["mirror_free"]["methods"]["M2A@0.5"]
    assert set(d["by_stratum"]) <= {"floor", "raised"} and d["by_stratum"]
    assert "SENSITIVITY ONLY" in d["sensitivity_tests"]["H1"]["label"]
    assert set(d["other_contrasts"]) == {"M2D_vs_M2A", "B3D_vs_B3A"}
    assert "quantiles_m" in d["path_difference_distribution"]["H2"]
    assert "does not establish anything about the ordinary mean" in res["interpretation"]
    dest = pipeline["root"] / "results/confirm/analysis"
    with gzip.open(dest / "per_trajectory.csv.gz", "rt") as f:
        lines = f.read().splitlines()
    assert len(lines) == 1 + 4 * 5 * 16 - 15                       # the failed method has one row, not 16
    assert json.loads((dest / "repro.json").read_text())["audit_binding"]["mode"] == "confirm"


@needs_private
def test_restart_plans_nothing_and_keeps_records(pipeline):
    p = pipeline
    before = {f.name: f.read_bytes() for f in (p["out"] / "scenes").iterdir()}
    with at(p["root"]):
        launcher.run(p["cfg"], p["scenes"], p["positions"], p["meta"], p["logits_dir"], p["out"], workers=2)
    assert {f.name: f.read_bytes() for f in (p["out"] / "scenes").iterdir()} == before   # failure not replanned


@needs_private
def test_concurrent_launch_is_refused(pipeline):
    p = pipeline
    with at(p["root"]):
        lock = launcher.acquire_lock(p["out"])
        try:
            with pytest.raises(SystemExit, match="lock"):
                launcher.run(p["cfg"], p["scenes"], p["positions"], p["meta"], p["logits_dir"], p["out"], workers=1)
        finally:
            lock.close()


@needs_private
def test_analysis_is_run_once(pipeline):
    with at(pipeline["root"]), pytest.raises(FileExistsError):
        analyze.run_all(pipeline["out"], "audit.json", "confirm", dict(analyze.DEFAULT, n_boot=10),
                        pipeline["root"] / "results/confirm/analysis")


# ---------------------------------------------------------------- finding 2: audit binding
@needs_private
def test_renamed_benchmark_audit_is_rejected(pipeline, tmp_path):
    # review 5 counterexample: a self-consistent benchmark output with its passed audit renamed audit.json
    bench = REAL / "outputs/phase3_benchmark/w4_s24_review4"
    if not bench.exists():
        pytest.skip("benchmark smoke output not present")
    baud = audit.audit("benchmark", bench)                      # real benchmark definition (real ROOT)
    assert baud["passed"]
    root = clone(pipeline, tmp_path)
    planning = root / "results/confirm/planning"
    shutil.rmtree(planning)
    shutil.copytree(bench, planning, ignore=shutil.ignore_patterns("audit_smoke.json", "smoke_analysis",
                                                                   "analysis_smoke.json"))
    (planning / "audit.json").write_text(json.dumps(baud))
    with at(root), pytest.raises(SystemExit, match="not bound"):
        analyze.load_audited(planning, "audit.json", "confirm")


@needs_private
def test_audit_from_another_freeze_or_with_later_changes_is_rejected(pipeline, tmp_path):
    root = clone(pipeline, tmp_path)
    planning = root / "results/confirm/planning"
    aud = json.loads((planning / "audit.json").read_text())
    with at(root):
        bad = dict(aud, binding=dict(aud["binding"], design_sha256="0" * 64))
        (planning / "audit.json").write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match="not bound"):
            analyze.load_audited(planning, "audit.json", "confirm")
        (planning / "audit.json").write_text(json.dumps(aud))
        name = sorted(aud["record_sha256"])[0]
        shutil.copy(planning / "scenes" / name, planning / "scenes" / ("99999_x.npz"))       # extra file
        with pytest.raises(SystemExit, match="differs from the audited record set"):
            analyze.load_audited(planning, "audit.json", "confirm")
        (planning / "scenes" / "99999_x.npz").unlink()
        man = json.loads((planning / "manifest.json").read_text())
        man["note"] = "edited"
        (planning / "manifest.json").write_text(json.dumps(man))
        with pytest.raises(SystemExit, match="manifest changed"):
            analyze.load_audited(planning, "audit.json", "confirm")


@needs_private
def test_failed_audit_blocks_analysis(pipeline, tmp_path):
    root = clone(pipeline, tmp_path)
    planning = root / "results/confirm/planning"
    f = sorted((planning / "scenes").glob("00000_*.npz"))[0]
    z = dict(np.load(f))
    z["B1/path_length"] = z["B1/path_length"] + 0.3
    f.unlink()
    np.savez_compressed(f, **z)
    with at(root):
        aud = audit.audit("confirm", planning)
        assert not aud["passed"] and any("path length" in e for e in aud["errors"])
        (planning / "audit.json").write_text(json.dumps(aud))
        with pytest.raises(SystemExit, match="did not pass"):
            analyze.load_audited(planning, "audit.json", "confirm")


@needs_private
def test_tampered_frozen_inputs_stop_launcher_and_audit(pipeline, tmp_path):
    root = clone(pipeline, tmp_path)
    meta = root / "data/metadata/confirm.jsonl"
    meta.write_text(meta.read_text() + "\n")
    with at(root):
        with pytest.raises(SystemExit, match="changed"):
            launcher.load_config(argparse.Namespace(mode="confirm"))
        with pytest.raises(SystemExit, match="changed"):
            audit.audit("confirm", root / "results/confirm/planning")


# ---------------------------------------------------------------- finding 3: selection validation
@needs_private
def test_selection_is_recomputed_and_validated(tmp_path):
    root = make_root(tmp_path / "r")
    with at(root):
        config_and_design(root)
        generate(root)
        prepare.cmd_scene_list(None)
        scenes = (root / "results/confirm_freeze/scenes.txt").read_text().split()
        (root / "results/confirm_freeze/scenes.txt").write_text("\n".join([scenes[1], scenes[0]] + scenes[2:]) + "\n")
        with pytest.raises(SystemExit, match="differs from the selection rule"):
            prepare.cmd_freeze_inputs(None)                     # wrong order
        (root / "results/confirm_freeze/scenes.txt").write_text("\n".join(scenes[:2] + [scenes[0]] + scenes[3:]) + "\n")
        with pytest.raises(SystemExit, match="duplicate scenes"):
            prepare.cmd_freeze_inputs(None)
        (root / "results/confirm_freeze/scenes.txt").write_text("\n".join(scenes) + "\n")
        sel = json.loads((root / "results/confirm_freeze/scene_selection.json").read_text())
        (root / "results/confirm_freeze/scene_selection.json").write_text(json.dumps(dict(sel, eligible_positions=[0, 2])))
        with pytest.raises(SystemExit, match="selection record"):
            prepare.cmd_freeze_inputs(None)


def test_duplicate_or_out_of_range_metadata_is_refused():
    rows = renamed_rows()
    split = [r["scene_id"] for r in rows]
    R = [40000, 40000 + N_CAND]
    with pytest.raises(SystemExit, match="duplicate"):
        prepare.select_scenes(rows + [rows[3]], 3, 1, R, split)
    with pytest.raises(SystemExit, match="outside the frozen seed range"):
        prepare.select_scenes(rows + [dict(rows[0], seed=50000, scene_id="confirm_050000")], 3, 1, R, split)


# ---------------------------------------------------------------- finding 7: fixed candidate population
def test_insufficient_candidate_population_stops_without_extension():
    rows = renamed_rows()
    with pytest.raises(SystemExit, match="insufficient"):
        prepare.select_scenes(rows, 100, 1, [40000, 40000 + N_CAND], [r["scene_id"] for r in rows])


# ---------------------------------------------------------------- findings 1 and 4: detector provenance and integrity
@needs_private
def test_modified_image_after_inputs_freeze_is_refused(tmp_path):
    root, lookup = build_until_inputs(tmp_path / "r")
    scenes = (root / "results/confirm_freeze/scenes.txt").read_text().split()
    p = root / f"data/rgb/confirm/{scenes[2]}.png"
    a = np.asarray(Image.open(p)).copy()
    a[0, 0] = 255 - a[0, 0]
    Image.fromarray(a).save(p)
    with at(root), pytest.raises(SystemExit, match="differs from the inputs freeze"):
        prepare.cmd_logits(None, infer=fake_infer(lookup), env=ENV)


@needs_private
def test_modified_model_config_is_refused(tmp_path):
    root, lookup = build_until_inputs(tmp_path / "r")
    cfgf = root / CHECKPOINT / "config.json"
    cfgf.write_text(cfgf.read_text().replace("{", "{ ", 1))
    with at(root), pytest.raises(SystemExit, match="changed"):
        prepare.cmd_logits(None, infer=fake_infer(lookup), env=ENV)


@needs_private
def test_modified_model_config_before_inputs_freeze_is_refused(tmp_path):
    root = make_root(tmp_path / "r")
    with at(root):
        config_and_design(root)
        generate(root)
        prepare.cmd_scene_list(None)
        cfgf = root / CHECKPOINT / "config.json"
        cfgf.write_text(cfgf.read_text().replace("{", "{ ", 1))
        with pytest.raises(SystemExit, match="checkpoint directory differs"):
            prepare.cmd_freeze_inputs(None)


@needs_private
def test_concurrent_detector_preparation_is_refused(tmp_path):
    root, lookup = build_until_inputs(tmp_path / "r")
    with at(root):
        with prepare.PrepareLock():
            with pytest.raises(SystemExit, match="another preparation step"):
                prepare.cmd_logits(None, infer=fake_infer(lookup), env=ENV)


@needs_private
def test_interrupted_finalisation_resumes_safely(tmp_path):
    root, lookup = build_until_inputs(tmp_path / "r")
    with at(root):
        with pytest.raises(RuntimeError, match="simulated interruption"):
            prepare.cmd_logits(None, infer=fake_infer(lookup), env=ENV, _crash_after_final=True)
        assert (prepare.LOGITS / "confirm_logits.npy").exists() and not (prepare.FREEZE / "logits.json").exists()
        (prepare.LOGITS / "partial" / "00000.npz.tmp999.npz").write_bytes(b"junk")    # leftover temporary
        calls = []
        prepare.cmd_logits(None, infer=lambda i, s: calls.append(1), env=ENV)          # no new inference needed
        assert not calls
        rec = json.loads((prepare.FREEZE / "logits.json").read_text())
        lg = np.load(prepare.LOGITS / "confirm_logits.npy")
        scenes = (prepare.FREEZE / "scenes.txt").read_text().split()
        assert lg.shape[0] == len(scenes) and rec["sha256"]["confirm_logits.npy"] == prepare.sha(prepare.LOGITS / "confirm_logits.npy")
        assert not list((prepare.LOGITS / "partial").glob("*.tmp*"))
        launcher.verify_freeze_chain(root)                                             # chain complete


@needs_private
def test_resumption_with_another_environment_or_corrupted_final_is_refused(tmp_path):
    root, lookup = build_until_inputs(tmp_path / "r")
    with at(root):
        with pytest.raises(RuntimeError):
            prepare.cmd_logits(None, infer=fake_infer(lookup), env=ENV, _crash_after_final=True)
        with pytest.raises(SystemExit, match="does not match"):
            prepare.cmd_logits(None, infer=fake_infer(lookup), env={"torch": "other version"})
        final = prepare.LOGITS / "confirm_logits.npy"
        a = np.load(final)
        a[0, 0, 0] += 1
        final.unlink()
        np.save(final, a)
        with pytest.raises(SystemExit, match="differs from the verified batches"):
            prepare.cmd_logits(None, infer=fake_infer(lookup), env=ENV)


@needs_private
def test_logit_rows_follow_the_scene_list_and_noise_seeds_follow_the_split(tmp_path):
    root, lookup = build_until_inputs(tmp_path / "r")
    seen = []

    def infer(imgs, seeds):
        seen.append(list(seeds))
        return fake_infer(lookup)(imgs, seeds)
    with at(root):
        prepare.cmd_logits(None, infer=infer, env=ENV)
        scenes = (prepare.FREEZE / "scenes.txt").read_text().split()
        split = (root / "data/splits/confirm.txt").read_text().split()
        assert seen == [[split.index(s) for s in scenes]]
        lg = np.load(prepare.LOGITS / "confirm_logits.npy").astype(np.float32)
        for k, s in enumerate(scenes):
            a = np.asarray(Image.open(root / f"data/rgb/confirm/{s}.png"), dtype=np.float32) / 255
            assert np.array_equal(lg[k], lookup[img_key(a)].astype(np.float16).astype(np.float32))
        with pytest.raises(SystemExit, match="already final"):
            prepare.cmd_logits(None, infer=infer, env=ENV)


# ---------------------------------------------------------------- review 6, blocker 1: audit population fields
@needs_private
def test_audit_population_fields_cannot_change_the_analysed_population(pipeline, tmp_path):
    """Only the audit's population fields are edited; binding, manifest, record set and record hashes stay valid."""
    root = clone(pipeline, tmp_path)
    planning = root / "results/confirm/planning"
    aud = json.loads((planning / "audit.json").read_text())
    el, fr, st = aud["eligible_positions"], aud["free_positions"], aud["strata"]
    flip = {"floor": "raised", "raised": "floor"}
    variants = {
        "omit an eligible scene": dict(aud, eligible_positions=el[1:]),
        "repeat a scene, same count": dict(aud, eligible_positions=[el[0], el[0]] + el[2:]),
        "include a control": dict(aud, eligible_positions=el + fr, free_positions=[]),
        "swap an eligible scene and a control": dict(aud, eligible_positions=el[:-1] + fr, free_positions=el[-1:]),
        "relabel a stratum": dict(aud, strata=dict(st, **{str(el[0]): flip[st[str(el[0])]]})),
    }
    with at(root):
        for name, bad in variants.items():
            (planning / "audit.json").write_text(json.dumps(bad))
            with pytest.raises(SystemExit, match="population fields differ"):
                analyze.load_audited(planning, "audit.json", "confirm")
        # forging the binding digest to match the edited lists is caught by the binding comparison
        bad = variants["omit an eligible scene"]
        pop = {k: bad[k] for k in analyze.POP_KEYS}
        forged = dict(bad, binding=dict(aud["binding"], population_sha256=audit.population_digest(pop)))
        (planning / "audit.json").write_text(json.dumps(forged))
        with pytest.raises(SystemExit, match="not bound"):
            analyze.load_audited(planning, "audit.json", "confirm")


def test_population_lists_must_partition_the_frozen_positions():
    pos = [0, 1, 2, 3]
    good = {"eligible_positions": [0, 1, 2], "free_positions": [3], "strata": {str(p): None for p in pos}}
    audit.check_population_lists(good, pos, 3, 1)
    for bad, msg in [(dict(good, eligible_positions=[0, 0, 1]), "duplicated"),
                     (dict(good, eligible_positions=[0, 1, 3]), "duplicated or overlapping"),
                     (dict(good, eligible_positions=[0, 1]), "partition"),
                     (dict(good, eligible_positions=[0, 1, 2, 7]), "partition"),
                     (dict(good, strata={"0": None}), "strata")]:
        with pytest.raises(SystemExit, match=msg):
            audit.check_population_lists(bad, pos, None, None)
    with pytest.raises(SystemExit, match="sizes"):
        audit.check_population_lists(good, pos, 2, 2)


@needs_private
def test_analysis_population_is_the_frozen_one(pipeline):
    res, d = pipeline["res"], pipeline["res"]["descriptives"]
    assert res["n_scenes"] == N_MIRROR and d["mirror_free"]["n"] == N_FREE
    assert res["audit"]["binding"]["population_sha256"]


# ---------------------------------------------------------------- review 6, blocker 2: complete candidate population
def _first_eligible_index(root):
    rows = [json.loads(l) for l in open(root / "data/metadata/confirm.jsonl")]
    return next(k for k, r in enumerate(rows) if r["mirror"] is not None and not core.goal_blocked(r))


@needs_private
def test_missing_candidate_seeds_are_refused(tmp_path):
    root = make_root(tmp_path / "r")
    with at(root):
        config_and_design(root)
        generate(root)
        meta, split = root / "data/metadata/confirm.jsonl", root / "data/splits/confirm.txt"
        lines, ids = meta.read_text().splitlines(keepends=True), split.read_text().split()
        k = _first_eligible_index(root)
        # the same early eligible seed removed from BOTH files; 4 eligible scenes remain (n = 3 needed)
        meta.write_text("".join(l for i, l in enumerate(lines) if i != k))
        split.write_text("\n".join(x for i, x in enumerate(ids) if i != k) + "\n")
        with pytest.raises(SystemExit, match="split file does not list the complete frozen seed range"):
            prepare.cmd_scene_list(None)
        split.write_text("\n".join(ids) + "\n")                            # metadata only
        with pytest.raises(SystemExit, match="candidate population incomplete"):
            prepare.cmd_scene_list(None)
        meta.write_text("".join(lines))
        split.write_text("\n".join(ids + [ids[0]]) + "\n")                 # duplicated split entry
        with pytest.raises(SystemExit, match="1 duplicates"):
            prepare.cmd_scene_list(None)
        split.write_text("\n".join([ids[1], ids[0]] + ids[2:]) + "\n")     # order (noise seed = split position)
        with pytest.raises(SystemExit, match="order differs"):
            prepare.cmd_scene_list(None)
        split.write_text("\n".join(ids + ["confirm_040012"]) + "\n")       # unexpected seed
        with pytest.raises(SystemExit, match="1 unexpected"):
            prepare.cmd_scene_list(None)
        split.write_text("\n".join(ids) + "\n")
        prepare.cmd_scene_list(None)                                       # complete population: accepted
        scenes = (prepare.FREEZE / "scenes.txt").read_text().split()
        assert scenes[0] == ids[k]                                         # the true first eligible seed


@needs_private
def test_complete_population_is_rechecked_at_inputs_freeze(tmp_path):
    root = make_root(tmp_path / "r")
    with at(root):
        config_and_design(root)
        generate(root)
        prepare.cmd_scene_list(None)
        meta, split = root / "data/metadata/confirm.jsonl", root / "data/splits/confirm.txt"
        lines, ids = meta.read_text().splitlines(keepends=True), split.read_text().split()
        last = len(ids) - 1                                                # a seed after the selection
        meta.write_text("".join(lines[:last]))
        split.write_text("\n".join(ids[:last]) + "\n")
        with pytest.raises(SystemExit, match="complete frozen seed range"):
            prepare.cmd_freeze_inputs(None)


# ---------------------------------------------------------------- review 6: detector resumption across batches
def _crash_on_call(lookup, n, log):
    def infer(imgs, seeds):
        log.append(list(seeds))
        if len(log) == n:
            raise RuntimeError("simulated crash")
        return fake_infer(lookup)(imgs, seeds)
    return infer


@needs_private
def test_detector_inference_resumes_across_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "BATCH", 2)                               # 4 scenes -> 2 batches
    root, lookup = build_until_inputs(tmp_path / "r")
    with at(root):
        assert json.loads((prepare.FREEZE / "design.json").read_text())["detector_inference"]["batch"] == 2
        first = []
        with pytest.raises(RuntimeError, match="simulated crash"):
            prepare.cmd_logits(None, infer=_crash_on_call(lookup, 2, first), env=ENV)
        part = prepare.LOGITS / "partial"
        assert sorted(f.name for f in part.glob("*.npz")) == ["00000.npz"]
        b0 = (part / "00000.npz").read_bytes()
        second = []
        prepare.cmd_logits(None, infer=_crash_on_call(lookup, 99, second), env=ENV)
        scenes = (prepare.FREEZE / "scenes.txt").read_text().split()
        split = (root / "data/splits/confirm.txt").read_text().split()
        assert second == [[split.index(s) for s in scenes[2:4]]]           # only the missing batch is computed
        assert (part / "00000.npz").read_bytes() == b0                      # the finished batch is reused unchanged
        lg = np.load(prepare.LOGITS / "confirm_logits.npy")
        for k, s in enumerate(scenes):
            a = np.asarray(Image.open(root / f"data/rgb/confirm/{s}.png"), dtype=np.float32) / 255
            assert np.array_equal(lg[k], lookup[img_key(a)].astype(np.float16))
        launcher.verify_freeze_chain(root)


@needs_private
def test_resumption_across_batches_refuses_other_environment_or_altered_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "BATCH", 2)
    root, lookup = build_until_inputs(tmp_path / "r")
    with at(root):
        with pytest.raises(RuntimeError):
            prepare.cmd_logits(None, infer=_crash_on_call(lookup, 2, []), env=ENV)
        calls = []
        with pytest.raises(SystemExit, match="does not match"):
            prepare.cmd_logits(None, infer=_crash_on_call(lookup, 99, calls), env={"torch": "other version"})
        assert not calls                                                    # refused before any inference
        f = prepare.LOGITS / "partial" / "00000.npz"
        z = dict(np.load(f))
        z["logits"] = z["logits"] + np.float16(1)                           # altered values, ids and provenance kept
        f.unlink()
        np.savez(f, **z)
        with pytest.raises(SystemExit, match="does not match"):
            prepare.cmd_logits(None, infer=_crash_on_call(lookup, 99, calls), env=ENV)
        assert not calls and not (prepare.LOGITS / "confirm_logits.npy").exists()
