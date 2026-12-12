"""Stage 4: freeze the configuration, then score frozen checkpoints on the test season.

1. ``freeze`` writes ``results/<owner>/stage4_freeze.json``. It reads no
   test race. It records the sha256 of ``src/**/*.py``, ``configs/*.yaml``,
   ``requirements.txt`` and every checkpoint to score. A freeze is never
   replaced silently: ``--amend REASON`` keeps the old one in
   ``amendments``, noting whether test results already existed.
2. ``run`` verifies the freeze. ``laps.load_race_lap_table`` verifies it
   again before it reads a test race, so any later edit blocks the test data.

Jobs: ``row`` scores the owner's driver-only + traffic-aware pair on all
four test races. ``column`` scores another circuit's pair on the owner's
test race.

Each test race gives two window sets. ``paired`` is the traffic-aware
windows; both variants are scored on them, the driver-only model on its
leading six channels. ``own`` is the driver-only windows, where car-ahead
changes are not rejected; only the driver-only model is scored there. Each
model applies its own training scaler. Nothing is refit.

References, on the same windows: ``persistence`` (last speed),
``linear`` (least-squares slope over the previous second), and two
track-profile baselines from the test circuit's own training-season laps.
``track_profile`` steps along the mean speed per 10 m of lap distance from
the cutoff; ``track_profile_offset`` also keeps the cutoff gap between
observed and profile speed. Skill is ``1 - MAE / reference MAE``.

Outputs, in ``results/<owner>/test/`` unless noted:

- ``error_matrix_long.csv``, ``error_matrix_improvement_long.csv``: the
  shared matrix contract on the paired windows (in ``test_column/`` for
  column jobs); the demo's 4 by 4 view reads these
- ``metrics.csv``: one tidy table, one row per session for every job,
  window set, forecast, slice (all; traffic group; speed phase; driver)
  and horizon (full and every 0.25 s step for ``all``; full for slices).
  MAE, RMSE, skill against every reference, window count
- ``summary.md``: the matrices and horizon tables, aggregated to cells
- ``test_windows_<owner>_<season>[_driver_only].csv.gz``: the owner's frozen test windows
- ``stage4_run.json``: counts, window-id hashes, provenance and timing

A cell is the unweighted mean of its weekends, each the unweighted mean of
its sessions, each the micro average over its windows. With one race per
test season, a session row is the cell. Test replays go to ``results/demo/``.

    .venv/bin/python -m src.f1_forecasting.final_evaluate freeze --owner Bahrain --row-seed 0 --column Monza:0
    .venv/bin/python -m src.f1_forecasting.final_evaluate verify --owner Bahrain
    .venv/bin/python -m src.f1_forecasting.final_evaluate run --owner Bahrain
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.f1_forecasting.baselines import speed_baselines
from src.f1_forecasting.download import ROOT
from src.f1_forecasting.evaluate import CANONICAL_CIRCUITS, DRIVER_ONLY, TRAFFIC_AWARE, evaluate_run, export_metrics
from src.f1_forecasting.manifest import SPLITS, weekend_id
from src.f1_forecasting.model import FORECAST_STEPS, MODEL_DEFINITION_VERSION, SAMPLE_RATE_HZ, TRAFFIC_AWARE_CHANNELS, load_forecaster
from src.f1_forecasting.windows import MAX_AGE_SECONDS, STRIDE_SECONDS

FREEZE_SCHEMA = "stage4-freeze-v1"
VARIANTS = (DRIVER_ONLY, TRAFFIC_AWARE)
REFERENCES = ("persistence", "linear", "track_profile", "track_profile_offset")
LOOKBACK_SECONDS = 1.0
CLOSE_GAP_SECONDS, CLEAR_GAP_SECONDS = 1.0, 2.0  # traffic groups, fixed before the first test run
PROFILE_BIN_M = 10.0
SHARED_FILES = ("error_matrix_long.csv", "error_matrix_improvement_long.csv")
STEP_LABELS = tuple(f"{(k + 1) / SAMPLE_RATE_HZ:g}s" for k in range(FORECAST_STEPS))


# ------------------------------------------------------------------- freeze

def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(root: Path = ROOT) -> dict[str, str]:
    files = [p for p in (root / "src").rglob("*.py") if "__pycache__" not in p.parts]
    files += list((root / "configs").glob("*.yaml")) + [p for p in [root / "requirements.txt"] if p.exists()]
    return {str(p.relative_to(root)): _sha256(p) for p in sorted(files)}


def test_season() -> int:
    (season,) = [year for year, split in SPLITS.items() if split == "test"]
    return season


def freeze_path_for(owner: str, root: Path = ROOT) -> Path:
    return root / "results" / owner.lower() / "stage4_freeze.json"


def _checkpoint(path: Path, circuit: str, variant: str, seed: int, root: Path) -> dict:
    import torch

    forecaster = load_forecaster(path)  # raises when missing or malformed
    if forecaster.data != "recorded" or (forecaster.circuit, forecaster.variant) != (circuit, variant):
        raise ValueError(f"{path} is not a recorded {circuit} {variant} checkpoint")
    record = torch.load(path, map_location="cpu", weights_only=False).get("record", {})
    if record.get("seed") not in (None, seed):
        raise ValueError(f"{path} records seed {record['seed']}, expected {seed}")
    if record.get("test_scored") or record.get("test_seasons_loaded"):
        raise ValueError(f"{path} says it has already seen the test season")
    return {"path": str(path.relative_to(root)), "sha256": _sha256(path),
            "best_validation_mae_kmh": record.get("best_validation_mae_kmh")}


def _checkpoint_hashes(jobs: list[dict]) -> list:
    return [(j["training_circuit"], j["seed"], v, c["sha256"]) for j in jobs for v, c in sorted(j["checkpoints"].items())]


def write_freeze(owner: str, *, row_seeds: list[int], columns: list[tuple[str, int]], amend: str | None = None,
                 root: Path = ROOT, checkpoint_dir: Path | None = None, record_git: bool = True) -> Path:
    """Write the owner's freeze. Reads no test-season data."""

    if owner not in CANONICAL_CIRCUITS or not (row_seeds or columns):
        raise ValueError("give a canonical --owner and at least one --row-seed or --column")
    checkpoint_dir = checkpoint_dir or root / "checkpoints"
    path = freeze_path_for(owner, root)
    if path.exists() and not amend:
        raise FileExistsError(f"{path} exists; pass --amend REASON to replace it with a record")
    out = Path("results") / owner.lower()
    plan = [("row", owner, seed, list(CANONICAL_CIRCUITS), out / "test") for seed in row_seeds]
    for circuit, seed in columns:
        if circuit == owner or circuit not in CANONICAL_CIRCUITS:
            raise ValueError(f"column {circuit}: must be another canonical circuit (the owner's own is in its row)")
        plan.append(("column", circuit, seed, [owner], out / "test_column"))
    cells = [(c, t, s) for _, c, s, tests, _ in plan for t in tests]
    if len(cells) != len(set(cells)):
        raise ValueError("a cell is listed twice")
    jobs = [{"role": role, "training_circuit": c, "seed": s, "test_circuits": tests, "output_dir": str(o),
             "checkpoints": {v: _checkpoint(checkpoint_dir / f"{c.lower()}_{v}_seed{s}.pt", c, v, s, root) for v in VARIANTS}}
            for role, c, s, tests, o in plan]
    season = test_season()
    freeze = {
        "schema": FREEZE_SCHEMA,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "owner_circuit": owner,
        "test_season": season,
        "test_weekends": {c: weekend_id(season, c) for c in CANONICAL_CIRCUITS},
        "test_data_read_before_freeze": False,
        "jobs": jobs,
        "settings": {
            "model_definition_version": MODEL_DEFINITION_VERSION, "sample_rate_hz": SAMPLE_RATE_HZ,
            "forecast_steps": FORECAST_STEPS, "stride_seconds": STRIDE_SECONDS, "max_reading_age_seconds": MAX_AGE_SECONDS,
            "baseline_lookback_seconds": LOOKBACK_SECONDS, "traffic_group_gaps_s": [CLOSE_GAP_SECONDS, CLEAR_GAP_SECONDS],
            "profile_bin_m": PROFILE_BIN_M, "references": list(REFERENCES),
        },
        "source_sha256": source_hashes(root),
        "amendments": [],
    }
    if record_git:
        from src.f1_forecasting.train import _git_state, write_source_snapshot

        freeze["git"] = _git_state()
        if freeze["git"].get("git_dirty") and freeze["git"].get("git_commit"):
            snapshot = root / out / "stage4_source_snapshot.tar.gz"
            write_source_snapshot(snapshot)
            freeze["git"]["source_snapshot"] = str(snapshot.relative_to(root))
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        had_results = (root / out / "test" / "stage4_run.json").exists()
        freeze["amendments"] = previous.get("amendments", []) + [{
            "replaced_freeze_created_utc": previous["created_utc"], "replaced_freeze_sha256": _sha256(path),
            "reason": amend, "test_results_existed_when_replaced": had_results,
            "checkpoints_unchanged": _checkpoint_hashes(previous["jobs"]) == _checkpoint_hashes(jobs),
        }]
        freeze["test_data_read_before_freeze"] = had_results or previous.get("test_data_read_before_freeze", False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    return path


def verify_freeze(path: Path, root: Path | None = None) -> dict:
    """Raise unless source, configs and checkpoints match the freeze. Returns the freeze and its sha256."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no freeze at {path}; run the freeze command first")
    root = root or path.resolve().parents[2]
    freeze = json.loads(path.read_text(encoding="utf-8"))
    if freeze.get("schema") != FREEZE_SCHEMA:
        raise ValueError(f"{path} is not a {FREEZE_SCHEMA} file")
    now, then = source_hashes(root), freeze["source_sha256"]
    changed = sorted(n for n in now.keys() | then.keys() if now.get(n) != then.get(n))
    if changed:
        raise ValueError("source or config changed since the freeze: " + ", ".join(changed))
    for job in freeze["jobs"]:
        for entry in job["checkpoints"].values():
            file = root / entry["path"]
            if not file.exists() or _sha256(file) != entry["sha256"]:
                raise ValueError(f"checkpoint {entry['path']} changed or is missing since the freeze")
    if freeze["test_season"] != test_season():
        raise ValueError("the test season in SPLITS differs from the freeze")
    return {"freeze": freeze, "freeze_sha256": _sha256(path)}


# ---------------------------------------------------- references and labels

def traffic_groups(inputs: np.ndarray, channels: tuple[str, ...]) -> np.ndarray:
    """``close`` / ``intermediate`` / ``clear_air`` from the time gap to the car ahead at the cutoff."""

    last = inputs[:, -1, :]
    valid = last[:, channels.index("car_ahead_valid")] > 0.5
    speed_ms = last[:, channels.index("speed")] / 3.6
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_s = np.where(valid & (speed_ms > 0.1), last[:, channels.index("distance_to_car_ahead")] / speed_ms, np.inf)
    return np.select([gap_s <= CLOSE_GAP_SECONDS, gap_s <= CLEAR_GAP_SECONDS], ["close", "intermediate"], "clear_air")


def build_speed_profile(lap_table: pd.DataFrame, bin_m: float = PROFILE_BIN_M) -> dict:
    """Mean speed per ``bin_m`` of lap distance. Length: median distance per lap; empty bins interpolated."""

    per_lap = lap_table.groupby(["weekend", "driver", "lap"])["distance"].max().to_numpy(dtype=float)
    n_bins = int(np.ceil(np.median(per_lap) / bin_m))
    distance, speed = lap_table["distance"].to_numpy(float), lap_table["speed"].to_numpy(float)
    keep = np.isfinite(distance) & np.isfinite(speed) & (distance >= 0) & (distance < n_bins * bin_m)
    index = (distance[keep] // bin_m).astype(int)
    counts = np.bincount(index, minlength=n_bins)
    filled = counts > 0
    if filled.sum() < 2:
        raise ValueError("too few readings to build a speed profile")
    centers = (np.arange(n_bins) + 0.5) * bin_m
    means = np.bincount(index, weights=speed[keep], minlength=n_bins)[filled] / counts[filled]
    return {"centers_m": centers, "speed_kmh": np.interp(centers, centers[filled], means),
            "length_m": n_bins * bin_m, "laps": int(per_lap.size)}


def profile_forecasts(profile: dict, inputs: np.ndarray, channels: tuple[str, ...], track_length_m: float) -> dict[str, np.ndarray]:
    """Step along the profile from the cutoff distance (``lap_progress * track_length_m``), wrapping at the lap end."""

    last = inputs[:, -1, :]
    observed = last[:, channels.index("speed")]
    start = last[:, channels.index("lap_progress")] * track_length_m

    def at(d):
        return np.interp(np.mod(d, profile["length_m"]), profile["centers_m"], profile["speed_kmh"], period=profile["length_m"])

    out = {}
    for name, shift in (("track_profile", 0.0), ("track_profile_offset", observed - at(start))):
        d, v, steps = start.copy(), observed.copy(), []
        for _ in range(FORECAST_STEPS):
            d = d + np.maximum(v, 0.0) / 3.6 / SAMPLE_RATE_HZ
            v = at(d) + shift
            steps.append(v)
        out[name] = np.stack(steps, axis=1)
    return out


# ------------------------------------------------------------------ metrics

def metric_rows(identity: dict, window_set: str, targets: np.ndarray, models: dict, references: dict,
                slices: dict, weekends: np.ndarray, sessions: np.ndarray, with_references: bool) -> list[dict]:
    """Tidy rows, one per session: MAE, RMSE and skill. Per-step horizons for slice ``all`` only.

    Reference rows (``role`` ``reference``) are written only when
    ``with_references``, so a race scored by several models lists them once.
    """

    every = {**models, **references}
    abs_err = {n: np.abs(f - targets) for n, f in every.items()}
    sq_err = {n: (f - targets) ** 2 for n, f in every.items()}
    reference_identity = {"role": "reference", "training_circuit": "", "seed": "", "test_circuit": identity["test_circuit"]}
    rows = []
    for slice_name, labels in slices.items():
        horizons = ("full",) + (STEP_LABELS if labels is None else ())
        for group in (["all"] if labels is None else sorted(set(labels.tolist()))):
            mask = np.ones(len(targets), bool) if labels is None else labels == group
            for weekend, session in dict.fromkeys(zip(weekends[mask], sessions[mask])):
                sel = mask & (weekends == weekend) & (sessions == session)
                mae = {n: np.r_[e[sel].mean(), e[sel].mean(axis=0)] for n, e in abs_err.items()}
                rmse = {n: np.sqrt(np.r_[e[sel].mean(), e[sel].mean(axis=0)]) for n, e in sq_err.items()}
                for name in list(models) + (list(references) if with_references else []):
                    is_model = name in models
                    for h, horizon in enumerate(horizons):
                        row = {**(identity if is_model else reference_identity), "window_set": window_set,
                               "forecast": name, "slice": slice_name, "group": group, "horizon": horizon,
                               "weekend": weekend, "session": session,
                               "mae": float(mae[name][h]), "rmse": float(rmse[name][h]), "n_windows": int(sel.sum())}
                        for ref in REFERENCES:
                            usable = is_model and ref in mae and mae[ref][h] > 0
                            row[f"skill_vs_{ref}"] = float(1 - mae[name][h] / mae[ref][h]) if usable else None
                        rows.append(row)
    return rows


def cells(metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate session rows to cells: mean over sessions in a weekend, then over weekends."""

    keys = ["role", "window_set", "training_circuit", "seed", "test_circuit", "forecast", "slice", "group", "horizon"]
    values = ["mae", "rmse"] + [c for c in metrics if c.startswith("skill_vs_")]
    weekend = metrics.groupby(keys + ["weekend"], dropna=False, sort=False)[values].mean()
    return weekend.groupby(keys, dropna=False, sort=False)[values].mean().reset_index()


def write_summary(path: Path, metrics: pd.DataFrame, record: dict) -> None:
    """Readable cell matrices from ``metrics``; every number is also in the CSV."""

    table = cells(metrics[metrics["slice"] == "all"])
    tests = [c for c in CANONICAL_CIRCUITS if c in set(table["test_circuit"])]

    def md(frame: pd.DataFrame, value: str) -> str:
        label = frame["forecast"] + " (reference)"
        label = label.where(frame["role"] == "reference",
                            frame["training_circuit"].astype(str) + " seed " + frame["seed"].astype(str) + " " + frame["forecast"])
        wide = frame.assign(label=label).pivot_table(index="label", columns="test_circuit", values=value, sort=False)
        lines = ["| | " + " | ".join(tests) + " |", "|---|" + "---|" * len(tests)]
        lines += [f"| {name} | " + " | ".join("" if pd.isna(row.get(t)) else f"{row[t]:.2f}" for t in tests) + " |"
                  for name, row in wide.iterrows()]
        return "\n".join(lines) + "\n"

    parts = [f"# Stage 4 test results, {record['test_season']} (historical replay)\n\n"
             f"Freeze `{record['freeze']}` (sha256 `{record['freeze_sha256'][:12]}`). Rows: training circuit, seed and "
             "model; columns: test race. Compare within a column; raw km/h across columns is not a model ranking. "
             "Every number is in `metrics.csv` (one row per session; with one race per test season a session is the cell).\n"]
    for window_set, title in (("paired", "Paired windows: traffic-aware windows, both variants"),
                              ("own", "Driver-only windows: driver-only model only")):
        chosen = table[(table["window_set"] == window_set) & (table["horizon"] == "full")]
        models = chosen[chosen["role"] != "reference"]
        parts.append(f"\n## {title}\n\n### MAE, full 2 s forecast (km/h)\n\n" + md(chosen, "mae"))
        for ref in ("persistence", "track_profile_offset"):
            parts.append(f"\n### Skill vs {ref} (1 - MAE / {ref} MAE)\n\n" + md(models, f"skill_vs_{ref}"))
    for horizon in ("0.5s", "1s", "2s"):
        chosen = table[(table["window_set"] == "paired") & (table["horizon"] == horizon)]
        parts.append(f"\n## MAE at {horizon}, paired windows (km/h)\n\n" + md(chosen, "mae"))
    parts.append("\n## Windows per test race\n\n| | paired | driver-only |\n|---|---|---|\n" + "".join(
        f"| {c} | {t['paired_windows']} | {t['own_windows']} |\n" for c, t in record["test_circuits"].items() if t["status"] == "ok"))
    parts += [f"\nNot scored: {c}: {t['error']}\n" for c, t in record["test_circuits"].items() if t["status"] != "ok"]
    path.write_text("".join(parts), encoding="utf-8")


# ---------------------------------------------------------------------- run

def _ids_body(ids) -> bytes:
    lines = ["weekend,session,driver,lap,cutoff_time"]
    lines += [f"{e.weekend},{e.session},{e.driver},{e.lap},{float(e.cutoff_time):.3f}" for e in ids]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _window_set(built, profile: dict, track_length_m: float, traffic: bool) -> dict:
    """Arrays, references and slice labels for one window set of one race."""

    from src.f1_forecasting.failure_analysis import phase_labels

    ids, history = built.example_ids, built.inputs[:, :, 0]
    drivers = np.asarray([e.driver for e in ids])
    slices = {"all": None, "phase": phase_labels(history[:, -1], built.targets), "driver": drivers}
    if traffic:
        slices["traffic_group"] = traffic_groups(built.inputs, built.channels)
    return {
        "built": built, "drivers": drivers, "slices": slices,
        "weekends": np.asarray([e.weekend for e in ids]), "sessions": np.asarray([e.session for e in ids]),
        "references": {**speed_baselines(history, FORECAST_STEPS, sample_rate_hz=SAMPLE_RATE_HZ, lookback_seconds=LOOKBACK_SECONDS),
                       **profile_forecasts(profile, built.inputs, built.channels, track_length_m)},
        "sha256": hashlib.sha256(_ids_body(ids)).hexdigest(),
    }


def _load_race(test: str, season: int, access, expected_weekend: str) -> tuple[dict, dict, dict]:
    """Both window sets of one test race, and what to record about them."""

    from src.f1_forecasting.laps import PUBLISHED_CIRCUIT_LENGTH_M, load_race_lap_table, training_seasons
    from src.f1_forecasting.window_audit import driver_only_table
    from src.f1_forecasting.windows import build_windows

    table, skipped = load_race_lap_table(test, season, traffic=True, frozen=access)
    paired_built, own_built = build_windows(table), build_windows(driver_only_table(table))
    if paired_built.channels != TRAFFIC_AWARE_CHANNELS or len(paired_built.targets) == 0:
        raise RuntimeError(f"{test}: unexpected channels or no windows")
    if {e.weekend for e in paired_built.example_ids} != {expected_weekend}:
        raise RuntimeError(f"{test}: windows are not all from {expected_weekend}")
    train_years = training_seasons()[0]
    profile = build_speed_profile(pd.concat([load_race_lap_table(test, y)[0] for y in train_years], ignore_index=True))
    paired = _window_set(paired_built, profile, PUBLISHED_CIRCUIT_LENGTH_M[test], traffic=True)
    own = _window_set(own_built, profile, PUBLISHED_CIRCUIT_LENGTH_M[test], traffic=False)
    groups, counts = np.unique(paired["slices"]["traffic_group"], return_counts=True)
    record = {
        "status": "ok", "weekend": expected_weekend, "laps": int(table.groupby(["driver", "lap"]).ngroups),
        "skipped_drivers": skipped, "paired_windows": len(paired_built.targets), "own_windows": len(own_built.targets),
        "paired_rejections": paired_built.rejections, "own_rejections": own_built.rejections,
        "paired_window_ids_sha256": paired["sha256"], "own_window_ids_sha256": own["sha256"],
        "traffic_group_counts": dict(zip(groups.tolist(), counts.tolist())),
        "track_profile": {"seasons": list(train_years), "laps": profile["laps"], "length_m": profile["length_m"]},
    }
    return paired, own, record


def _predict(forecaster, inputs: np.ndarray) -> np.ndarray:
    return np.concatenate([forecaster.predict(inputs[i:i + 4096]) for i in range(0, len(inputs), 4096)]).reshape(-1, FORECAST_STEPS)


def run(owner: str, *, root: Path = ROOT, write_replays: bool = True) -> dict:
    """Score every job in the owner's freeze on the test season."""

    from src.f1_forecasting.laps import FrozenTestAccess
    from src.f1_forecasting.replay import DEMO_DIR, save_replay
    from src.f1_forecasting.train import _git_state, driver_only_inputs, run_environment

    started = time.perf_counter()
    path = freeze_path_for(owner, root)
    verified = verify_freeze(path, root)
    freeze, season = verified["freeze"], verified["freeze"]["test_season"]
    access = FrozenTestAccess(str(path), verified["freeze_sha256"])
    out_dir = root / "results" / owner.lower() / "test"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = {(j["training_circuit"], j["seed"]): {v: load_forecaster(root / j["checkpoints"][v]["path"]) for v in VARIANTS}
              for j in freeze["jobs"]}
    shared: dict[str, list] = {}
    rows: list[dict] = []
    tests: dict[str, dict] = {}
    for test in CANONICAL_CIRCUITS:
        jobs = [j for j in freeze["jobs"] if test in j["test_circuits"]]
        if not jobs:
            continue
        loaded_at = time.perf_counter()
        print(f"loading {test} {season} (test)", flush=True)
        try:
            paired, own, tests[test] = _load_race(test, season, access, freeze["test_weekends"][test])
        except Exception as exc:  # noqa: BLE001 - recorded; the other races still run
            tests[test] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}
            print(f"  failed: {tests[test]['error']}", file=sys.stderr, flush=True)
            continue
        tests[test]["load_seconds"] = time.perf_counter() - loaded_at
        if test == owner:
            for suffix, window_set in (("", paired), ("_driver_only", own)):
                with gzip.GzipFile(out_dir / f"test_windows_{test.lower()}_{season}{suffix}.csv.gz", "wb", mtime=0) as handle:
                    handle.write(_ids_body(window_set["built"].example_ids))
        built = paired["built"]
        for k, job in enumerate(jobs):
            circuit, seed = job["training_circuit"], job["seed"]
            pair = models[(circuit, seed)]
            y_driver = _predict(pair[DRIVER_ONLY], driver_only_inputs(built.inputs, built.channels))
            y_traffic = _predict(pair[TRAFFIC_AWARE], built.inputs)
            y_own = _predict(pair[DRIVER_ONLY], own["built"].inputs)
            run_id = f"{circuit.lower()}_on_{test.lower()}_{season}_seed{seed}"
            shared.setdefault(job["output_dir"], []).append(evaluate_run(
                run_id=run_id, training_circuit=circuit, test_circuit=test, seed=seed, y_true=built.targets,
                y_pred=y_driver, y_pred_traffic_aware=y_traffic, speed_history=built.inputs[:, :, 0],
                weekend=paired["weekends"], session=paired["sessions"], lookback_seconds=LOOKBACK_SECONDS))
            identity = {"role": job["role"], "training_circuit": circuit, "seed": seed, "test_circuit": test}
            for window_set, data, preds in (("paired", paired, {DRIVER_ONLY: y_driver, TRAFFIC_AWARE: y_traffic}),
                                            ("own", own, {DRIVER_ONLY: y_own})):
                rows += metric_rows(identity, window_set, data["built"].targets, preds, data["references"],
                                    data["slices"], data["weekends"], data["sessions"], with_references=k == 0)
            if write_replays:
                ids = built.example_ids
                save_replay(DEMO_DIR / f"{run_id}.npz", y_true=built.targets, y_pred=y_driver, y_pred_traffic_aware=y_traffic,
                            speed_history=built.inputs[:, :, 0], weekend=paired["weekends"], session=paired["sessions"],
                            driver=paired["drivers"], lap=[e.lap for e in ids], cutoff_time=[e.cutoff_time for e in ids],
                            run_id=run_id, training_circuit=circuit, test_circuit=test, seed=seed, split="test",
                            data="recorded", checkpoint_driver_only=Path(job["checkpoints"][DRIVER_ONLY]["path"]).name,
                            checkpoint_traffic_aware=Path(job["checkpoints"][TRAFFIC_AWARE]["path"]).name)
            print(f"  scored {run_id}", flush=True)

    for directory, tables in shared.items():
        (root / directory).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as scratch:
            export_metrics(tables, scratch)
            for name in SHARED_FILES:
                shutil.copyfile(Path(scratch) / name, root / directory / name)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False, float_format="%.6g")
    record = {
        "freeze": str(path.relative_to(root)), "freeze_sha256": verified["freeze_sha256"],
        "run_finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "test_season": season, "test_circuits": tests,
        "run_environment": run_environment(), "git": _git_state(), "elapsed_seconds": time.perf_counter() - started,
    }
    write_summary(out_dir / "summary.md", metrics, record)
    (out_dir / "stage4_run.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return record


# ---------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    def column(text: str) -> tuple[str, int]:
        circuit, _, seed = text.partition(":")
        return circuit, int(seed)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("freeze", "verify", "run"))
    parser.add_argument("--owner", required=True, choices=CANONICAL_CIRCUITS)
    parser.add_argument("--row-seed", type=int, action="append", default=[], help="freeze: owner seed for the row")
    parser.add_argument("--column", type=column, action="append", default=[], help="freeze: CIRCUIT:SEED for the column")
    parser.add_argument("--amend", default=None, help="freeze: reason for replacing an existing freeze")
    parser.add_argument("--no-replays", action="store_true", help="run: skip the demo replay files")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        path = write_freeze(args.owner, row_seeds=args.row_seed, columns=args.column, amend=args.amend)
        late = json.loads(path.read_text(encoding="utf-8"))["test_data_read_before_freeze"]
        print(f"wrote {path.relative_to(ROOT)} ({'amended after test results existed' if late else 'no test race was read'})")
        return 0
    if args.command == "verify":
        print(f"freeze verified: sha256 {verify_freeze(freeze_path_for(args.owner))['freeze_sha256']}")
        return 0
    record = run(args.owner, write_replays=not args.no_replays)
    failed = [f"not scored: {c}: {t['error']}" for c, t in record["test_circuits"].items() if t["status"] != "ok"]
    print("\n".join([f"results: results/{args.owner.lower()}/test/summary.md"] + failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
