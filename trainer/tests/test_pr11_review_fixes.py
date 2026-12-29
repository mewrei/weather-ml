"""Regression tests for the PR #11 review findings. Run: `pytest trainer/tests` (needs numpy/pandas/lightgbm)."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import advection as adv  # noqa: E402
import train_weather as tw  # noqa: E402


# --- 1. Stage 1 must beat advection and persistence even when the bootstrap cannot run
def _reasons(**kw):
    base = dict(cand_rmse=10.0, persist_rmse=12.0, advect_rmse=11.0, cand_primary_bss=0.10, inc_primary_bss=0.10)
    base.update(kw)
    return tw.stage1_baseline_and_primary_reasons(**base)


def test_stage1_passes_when_beating_baselines():
    assert _reasons() == []


def test_stage1_tie_with_advection_rejected():
    assert any("advection" in r for r in _reasons(cand_rmse=11.0))


def test_stage1_tie_with_persistence_rejected():
    assert any("persistence" in r for r in _reasons(cand_rmse=12.0, advect_rmse=13.0))


def test_stage1_missing_baseline_rejected():
    assert any("missing_stage1_advection" in r for r in _reasons(advect_rmse=None))
    assert any("missing_stage1_persistence" in r for r in _reasons(persist_rmse=float("nan")))


# --- 2. Primary Success Metric is gated
def test_primary_bss_must_be_positive():
    assert any("<= 0" in r for r in _reasons(cand_primary_bss=0.0, inc_primary_bss=None))
    assert any("missing_stage1_primary" in r for r in _reasons(cand_primary_bss=None))


def test_primary_bss_not_worse_than_incumbent_beyond_tolerance():
    assert _reasons(cand_primary_bss=0.09, inc_primary_bss=0.10) == []
    assert any("incumbent" in r for r in _reasons(cand_primary_bss=0.05, inc_primary_bss=0.10))


# --- 3. Benchmark grows automatically, only with events disjoint from active checkpoints' train/val groups
def _gstats(names, live=()):
    return {
        n: {
            "kind": "live" if n in live else "historical",
            "t_min": i,
            "is_stormy": n not in live,
            "wet_samples": 10 + i,
            "max_site_dbz": 40.0,
        }
        for i, n in enumerate(names)
    }


def test_growth_only_picks_groups_outside_active_train_val():
    names = [f"g{i}" for i in range(12)]
    protected = {f"g{i}" for i in range(8)}
    added = tw.select_benchmark_growth({"g0"}, names, _gstats(names), protected)
    assert added and set(added) <= {"g8", "g9", "g10", "g11"}
    assert len(added) <= tw.BENCHMARK_GROWTH_MAX_PER_RUN


def test_growth_disabled_without_provenance_and_skips_newest_live_day():
    names = [f"g{i}" for i in range(12)]
    assert tw.select_benchmark_growth({"g0"}, names, _gstats(names), None) == []
    stats = _gstats(names, live={"g10", "g11"})
    added = tw.select_benchmark_growth({"g0"}, names, stats, set())
    assert "g11" not in added


def test_growth_keeps_train_val_headroom_and_total_cap():
    names = [f"g{i}" for i in range(6)]
    assert tw.select_benchmark_growth({"g0", "g1"}, names, _gstats(names), set()) == []
    names = [f"g{i}" for i in range(30)]
    bench = {f"g{i}" for i in range(tw.BENCHMARK_GROWTH_MAX_GROUPS)}
    assert tw.select_benchmark_growth(bench, names, _gstats(names), set()) == []


def test_active_training_groups_reads_all_active_stages():
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d)
        (ck / "s1").mkdir()
        (ck / "s2.pt").write_bytes(b"x")
        (ck / "current.json").write_text(
            json.dumps(
                {
                    "run_id": "r1",
                    "stage1_dir": "s1",
                    "stage2_best": "s2.pt",
                    "stage1_train_groups": ["a"],
                    "stage1_val_groups": ["b"],
                    "stage2_train_groups": ["c"],
                    "stage2_val_groups": ["d"],
                }
            )
        )
        assert tw.active_training_groups(ck) == {"a", "b", "c", "d"}
    with tempfile.TemporaryDirectory() as d:
        assert tw.active_training_groups(Path(d)) is None  # legacy/no provenance


def test_split_samples_grows_persisted_benchmark(monkeypatch):
    names = [f"hist_{i:02d}" for i in range(12)]
    samples = [
        {"group": n, "t": i * 1000 + k, "kind": "historical"} for i, n in enumerate(names) for k in range(3)
    ]
    monkeypatch.setattr(tw, "_group_storm_stats", lambda by_group, radar_arr: _gstats(sorted(by_group)))
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d)
        (ck / "s1").mkdir()
        (ck / "s2.pt").write_bytes(b"x")
        (ck / "current.json").write_text(
            json.dumps(
                {
                    "run_id": "r1",
                    "stage1_dir": "s1",
                    "stage2_best": "s2.pt",
                    "train_groups": names[:6],
                    "val_groups": names[6:7],
                }
            )
        )
        (ck / "benchmark_groups.json").write_text(json.dumps({"groups": [names[7]]}))
        _tr, _va, bench, _note, _kind = tw.split_samples(samples, None, ck, persist_benchmark=True)
        bench_groups = {s["group"] for s in bench}
        assert names[7] in bench_groups and len(bench_groups) > 1
        assert not bench_groups & set(names[:7])
        saved = json.loads((ck / "benchmark_groups.json").read_text())
        assert set(saved["groups"]) == bench_groups and saved["growth_log"]


# --- 4. prob_precip_site_60 semantics are as documented
def test_prob_precip_site_60_is_5km_20dbz_max_within_60min():
    spec = {k: (t, thr) for k, t, thr in tw.STAGE1_PROB_SPECS}
    assert spec["prob_precip_site_60"] == ("y_refl_5km_max60", 20.0)


# --- 5. advection coverage-hole fill is clear air (0 dBZ), intentionally, and never fabricates echoes
def test_advection_inflow_from_outside_coverage_fades_to_zero_not_echo():
    field = np.full((16, 16), 40.0, dtype=np.float32)
    field[:, :4] = np.nan  # coverage hole on the upwind side
    out = adv.advect_grid(field, 0.0, 0.1, 30.0)  # +3 px/30 min eastward: columns 4-6 pull from the hole
    assert np.array_equal(np.isfinite(out), np.isfinite(field))  # exact coverage mask preserved
    assert np.nanmax(out) <= 40.0 + 1e-4  # no echo amplification
    assert np.nanmin(out) >= 0.0
    assert out[8, 4] < 20.0  # hole inflow tapers toward clear air (0 dBZ), not toward t0 echoes


# --- Follow-up review (8ba9cc5)
def _write_current(ck: Path, train_groups, val_groups):
    (ck / "s1").mkdir(exist_ok=True)
    (ck / "s2.pt").write_bytes(b"x")
    (ck / "current.json").write_text(
        json.dumps(
            {"run_id": "r1", "stage1_dir": "s1", "stage2_best": "s2.pt", "train_groups": train_groups, "val_groups": val_groups}
        )
    )


def _hist_samples(names):
    return [{"group": n, "t": i * 1000 + k, "kind": "historical"} for i, n in enumerate(names) for k in range(3)]


def test_reseed_excludes_active_checkpoint_train_val_groups(monkeypatch):
    names = [f"hist_{i:02d}" for i in range(16)]
    monkeypatch.setattr(tw, "_group_storm_stats", lambda by_group, radar_arr: _gstats(sorted(by_group)))
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d)
        protected = names[:10]
        _write_current(ck, protected[:8], protected[8:])
        (ck / "benchmark_groups.json").write_text(json.dumps({"groups": [names[1], names[4]]}))
        _tr, _va, bench, _n, _k = tw.split_samples(_hist_samples(names), None, ck, persist_benchmark=True, reseed_benchmark=True)
        bench_groups = {s["group"] for s in bench}
        assert bench_groups and not bench_groups & set(protected)
        saved = json.loads((ck / "benchmark_groups.json").read_text())
        assert set(saved["groups"]) == bench_groups and saved["previous_groups"] == [names[1], names[4]]


def test_reseed_keeps_old_set_when_too_few_disjoint_groups(monkeypatch):
    names = [f"hist_{i:02d}" for i in range(8)]
    monkeypatch.setattr(tw, "_group_storm_stats", lambda by_group, radar_arr: _gstats(sorted(by_group)))
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d)
        _write_current(ck, names[:6], names[6:7])  # only hist_07 is disjoint
        (ck / "benchmark_groups.json").write_text(json.dumps({"groups": [names[7]]}))
        before = (ck / "benchmark_groups.json").read_text()
        _tr, _va, bench, _n, _k = tw.split_samples(_hist_samples(names), None, ck, persist_benchmark=True, reseed_benchmark=True)
        assert {s["group"] for s in bench} == {names[7]}
        assert (ck / "benchmark_groups.json").read_text() == before


def test_growth_prunes_benchmark_groups_the_incumbent_trained_on(monkeypatch):
    names = [f"hist_{i:02d}" for i in range(12)]
    monkeypatch.setattr(tw, "_group_storm_stats", lambda by_group, radar_arr: _gstats(sorted(by_group)))
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d)
        _write_current(ck, names[:6], names[6:7])
        (ck / "benchmark_groups.json").write_text(json.dumps({"groups": [names[2], names[8]]}))
        _tr, _va, bench, _n, _k = tw.split_samples(_hist_samples(names), None, ck, persist_benchmark=True)
        bench_groups = {s["group"] for s in bench}
        assert names[2] not in bench_groups and names[8] in bench_groups
        saved = json.loads((ck / "benchmark_groups.json").read_text())
        assert saved["growth_log"][-1]["pruned"] == [names[2]]
    assert tw.prune_benchmark_in_sample({"a"}, {"a"}) == []  # never prunes to empty


def test_initial_promotion_stage2_baseline_bound():
    assert tw.stage2_initial_baseline_reasons(5.0, 6.0, 6.0) == []
    assert tw.stage2_initial_baseline_reasons(9.0, 6.0, 6.0)
    assert tw.stage2_initial_baseline_reasons(5.0, None, None)
    assert tw.stage2_initial_baseline_reasons(None, 6.0, 6.0)


def test_stall_note_when_primary_classifiers_skipped():
    prom = {"stage1_promoted": False, "stage1_rejection_reasons": ["missing_stage1_primary_bss_vs_advection_require_force_promote"]}
    s1 = {"exceedance_classifiers": {"prob_refl35_25km_30": {"skipped": "insufficient class balance (pos=0, neg=40)"}}}
    note = tw.stage1_primary_stall_note(s1, prom)
    assert note and "prob_refl35_25km_30" in note and "force-promote" in note
    assert tw.stage1_primary_stall_note(s1, {"stage1_promoted": True}) is None
