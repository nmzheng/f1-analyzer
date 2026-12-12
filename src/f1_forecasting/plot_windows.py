"""Check and plot the timestamp alignment of forecasting windows.

The PDF asks to "verify timestamp alignment on plotted examples" before
training. This module does that two ways for one race:

1. ``verify_alignment`` rebuilds every kept window from the raw telemetry
   readings without using ``windows.py`` internals: each 4 Hz grid value is
   the newest reading at or before that grid time. It compares the result
   with ``build_windows`` and checks that no input step uses a reading
   after the cutoff.
2. ``verify_car_ahead`` (``--car-ahead``) checks every kept traffic-aware
   window's car-ahead channels against that car's raw readings.
3. ``plot_lap`` draws one lap: the raw readings, the 4 Hz grid values, one
   kept window (10 s input, cutoff, 2 s target) and, where the lap has one,
   a window rejected for a telemetry gap.

The test season is never loaded: ``laps.load_race_lap_table`` refuses it.

Run from the repository root:

    .venv/bin/python -m src.f1_forecasting.plot_windows --circuit Bahrain --season 2023 --car-ahead

Without --driver and --lap it picks the first lap (in driver, lap order)
that has both a kept window and a gap-rejected window. Saves
results/<circuit>/window_alignment_<season>_<driver>_lap<lap>.png and
results/<circuit>/window_alignment_<season>.json.
"""

from __future__ import annotations

import argparse
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.f1_forecasting.download import ROOT
from src.f1_forecasting.evaluate import CANONICAL_CIRCUITS
from src.f1_forecasting.model import FORECAST_STEPS, INPUT_STEPS, SAMPLE_RATE_HZ
from src.f1_forecasting.windows import MAX_AGE_SECONDS, STRIDE_SECONDS, build_windows

_DT = 1.0 / SAMPLE_RATE_HZ
# Grid offsets of the 48-step span relative to the cutoff, in steps.
_SPAN = np.arange(-(INPUT_STEPS - 1), FORECAST_STEPS + 1)
_DRIVER_CHANNELS = ("speed", "throttle", "brake", "rpm", "gear")


def _lap_groups(table: pd.DataFrame) -> dict[tuple, pd.DataFrame]:
    return {
        key: group.sort_values("time", kind="mergesort")
        for key, group in table.groupby(["weekend", "session", "driver", "lap"], sort=True)
    }


def lap_candidates(times: np.ndarray) -> dict:
    """Independent grid and candidate cutoffs for one lap's sorted reading times.

    Returns grid times, each grid point's source reading index (-1 if none),
    its age, and the candidate cutoff indices with whether each span is fresh.
    """

    t0, t1 = float(times[0]), float(times[-1])
    n = int(round((t1 - t0) * SAMPLE_RATE_HZ)) + 1
    grid = t0 + np.arange(n) * _DT
    grid = grid[grid <= t1 + 1e-8]
    source = np.searchsorted(times, grid, side="right") - 1
    age = grid - times[np.clip(source, 0, None)]
    fresh = (source >= 0) & (age <= MAX_AGE_SECONDS + 1e-9)
    stride = int(round(STRIDE_SECONDS * SAMPLE_RATE_HZ))
    cutoffs = np.arange(INPUT_STEPS - 1, len(grid) - FORECAST_STEPS, stride)
    span_fresh = np.array([fresh[c + _SPAN].all() for c in cutoffs], dtype=bool)
    return {"grid": grid, "source": source, "age": age, "fresh": fresh, "cutoffs": cutoffs, "span_fresh": span_fresh}


def verify_alignment(table: pd.DataFrame) -> dict:
    """Compare ``build_windows`` with an independent rebuild of every kept window.

    ``table`` is a driver-only lap table. Raises AssertionError on any
    mismatch. Returns counts for the report.
    """

    built = build_windows(table)
    laps = _lap_groups(table)
    kept_by_lap: dict[tuple, int] = {}
    max_diff = 0.0
    first_target_from_before_cutoff = 0
    for i, ex in enumerate(built.example_ids):
        key = (ex.weekend, ex.session, ex.driver, ex.lap)
        lap = laps[key]
        times = lap["time"].to_numpy(dtype=np.float64)
        # Grid times as the documented rule defines them: lap's first reading
        # plus k / 4 s. Rebuilding them as cutoff + j / 4 s can differ in the
        # last bit and flip a reading that falls exactly on a grid time.
        k = int(round((ex.cutoff_time - times[0]) * SAMPLE_RATE_HZ)) + _SPAN
        span_times = times[0] + k / float(SAMPLE_RATE_HZ)
        assert abs(span_times[INPUT_STEPS - 1] - ex.cutoff_time) < 1e-9, f"{key}: cutoff is off the 4 Hz grid"
        source = np.searchsorted(times, span_times, side="right") - 1
        assert (source >= 0).all(), f"{key}: grid point before the lap's first reading"
        age = span_times - times[source]
        assert (age <= MAX_AGE_SECONDS + 1e-6).all(), f"{key}: stale reading inside a kept window"
        inputs = source[:INPUT_STEPS]
        assert (times[inputs] <= ex.cutoff_time + 1e-9).all(), f"{key}: input uses a reading after the cutoff"
        expected = lap[list(_DRIVER_CHANNELS)].to_numpy(dtype=np.float64)[source]
        got_inputs = built.inputs[i, :, : len(_DRIVER_CHANNELS)]
        diff = max(
            float(np.max(np.abs(got_inputs - expected[:INPUT_STEPS]))),
            float(np.max(np.abs(built.targets[i] - expected[INPUT_STEPS:, 0]))),
        )
        assert diff < 1e-6, f"{key} cutoff {ex.cutoff_time}: window differs from raw readings by {diff}"
        max_diff = max(max_diff, diff)
        # A target grid point lies after the cutoff, but forward filling can
        # still copy a reading taken at or before the cutoff into it.
        if times[source[INPUT_STEPS]] <= ex.cutoff_time + 1e-9:
            first_target_from_before_cutoff += 1
        kept_by_lap[key] = kept_by_lap.get(key, 0) + 1

    # Independent candidate and gap-rejection counts.
    candidates = 0
    gap_rejected = 0
    for key, lap in laps.items():
        c = lap_candidates(lap["time"].to_numpy(dtype=np.float64))
        candidates += len(c["cutoffs"])
        gap_rejected += int((~c["span_fresh"]).sum())
    n_kept = len(built.example_ids)
    assert candidates == n_kept + sum(built.rejections.values()), "candidate counts disagree"
    assert gap_rejected == built.rejections["gap"], "gap rejection counts disagree"
    return {
        "windows_checked": n_kept,
        "max_abs_difference": max_diff,
        "inputs_after_cutoff": 0,
        "independent_candidates": candidates,
        "independent_gap_rejections": gap_rejected,
        "build_windows_rejections": {k: int(v) for k, v in built.rejections.items()},
        "first_target_step_copied_from_a_reading_at_or_before_cutoff": first_target_from_before_cutoff,
        "first_target_step_copied_fraction": first_target_from_before_cutoff / n_kept if n_kept else None,
    }


# Traffic channels in a traffic-aware window, after the six driver-only ones.
_AHEAD_TABLE_COLUMNS = ("gap_m", "ahead_speed", "relative_speed", "ahead_throttle", "ahead_brake", "ahead_rpm", "ahead_gear")
_N_DRIVER_ONLY = 6


def raw_cars_from_session(session) -> dict[str, dict[str, np.ndarray]]:
    """Every car's raw readings keyed by driver code, read straight from FastF1.

    Built here rather than with ``laps.py`` helpers, so the car-ahead check
    does not reuse the code it is checking.
    """

    codes = session.laps.drop_duplicates("DriverNumber").set_index("DriverNumber")["Driver"]
    cars = {}
    for number, code in codes.items():
        if str(number) not in session.car_data:
            continue
        car = session.car_data[str(number)]
        t = car["SessionTime"].dt.total_seconds().to_numpy(dtype=np.float64)
        order = np.argsort(t, kind="mergesort")
        cars[str(code)] = {
            "time": t[order],
            "speed": car["Speed"].to_numpy(dtype=np.float64)[order],
            "throttle": car["Throttle"].to_numpy(dtype=np.float64)[order],
            "brake": car["Brake"].to_numpy().astype(np.float64)[order],
            "rpm": car["RPM"].to_numpy(dtype=np.float64)[order],
            "gear": car["nGear"].to_numpy(dtype=np.float64)[order],
        }
    return cars


def verify_car_ahead(table: pd.DataFrame, raw_cars: dict[str, dict[str, np.ndarray]]) -> dict:
    """Check every kept traffic-aware window's car-ahead channels.

    ``table`` is a traffic-aware lap table. For each input step of each kept
    window, the step's source row is the driver's newest reading at or before
    the grid time. Checks, raising AssertionError on any failure:

    - ``car_ahead_valid`` matches that row, and invalid steps are all zero
    - valid steps name one car only within the window
    - that car's speed, throttle, brake, rpm and gear equal its newest raw
      reading at or before the driver's reading, no older than the maximum
      age, and taken at or before the cutoff
    - relative speed is the driver's speed minus that car's speed
    - the gap is finite and not negative

    The gap itself comes from FastF1 ``calculate_driver_ahead`` and is not
    recomputed here.
    """

    built = build_windows(table)
    if built.inputs.shape[2] != _N_DRIVER_ONLY + len(_AHEAD_TABLE_COLUMNS) + 1:
        raise ValueError("verify_car_ahead needs a traffic-aware lap table")
    laps = {}
    for key, lap in _lap_groups(table).items():
        laps[key] = {
            "time": lap["time"].to_numpy(dtype=np.float64),
            "speed": lap["speed"].to_numpy(dtype=np.float64),
            "valid": lap["ahead_valid"].to_numpy(dtype=np.float64),
            "ahead_id": lap["ahead_id"].to_numpy(dtype=object),
            "columns": lap[list(_AHEAD_TABLE_COLUMNS)].to_numpy(dtype=np.float64),
        }
    valid_steps = 0
    windows_without_car = 0
    ages: list[np.ndarray] = []
    for i, ex in enumerate(built.example_ids):
        lap = laps[(ex.weekend, ex.session, ex.driver, ex.lap)]
        times = lap["time"]
        k = int(round((ex.cutoff_time - times[0]) * SAMPLE_RATE_HZ)) + _SPAN[:INPUT_STEPS]
        source = np.searchsorted(times, times[0] + k / float(SAMPLE_RATE_HZ), side="right") - 1
        traffic = built.inputs[i, :, _N_DRIVER_ONLY:]
        flag = lap["valid"][source]
        where = f"{ex.driver} lap {ex.lap} cutoff {ex.cutoff_time:.3f}"
        assert np.array_equal(traffic[:, -1], flag), f"{where}: car_ahead_valid differs from the source rows"
        invalid = flag == 0
        assert (traffic[invalid] == 0).all(), f"{where}: an invalid step has non-zero traffic channels"
        valid = ~invalid
        if not valid.any():
            windows_without_car += 1
            continue
        rows = source[valid]
        assert np.array_equal(traffic[valid, :-1], lap["columns"][rows]), f"{where}: traffic channels differ from the source rows"
        identities = set(lap["ahead_id"][rows])
        assert len(identities) == 1, f"{where}: the input history names {sorted(map(str, identities))}"
        car = raw_cars[identities.pop()]
        ego_t = times[rows]
        at = np.searchsorted(car["time"], ego_t, side="right") - 1
        assert (at >= 0).all(), f"{where}: no car-ahead reading before the driver's reading"
        age = ego_t - car["time"][at]
        assert (age <= MAX_AGE_SECONDS + 1e-9).all(), f"{where}: car-ahead reading older than the maximum age"
        assert (car["time"][at] <= ex.cutoff_time + 1e-9).all(), f"{where}: car-ahead reading after the cutoff"
        expected = np.column_stack([car[c][at] for c in ("speed", "throttle", "brake", "rpm", "gear")])
        got = traffic[valid][:, [1, 3, 4, 5, 6]]
        assert np.allclose(got, expected, rtol=0, atol=1e-9), f"{where}: car-ahead channels differ from its raw readings"
        relative = lap["speed"][rows] - car["speed"][at]
        assert np.allclose(traffic[valid, 2], relative, rtol=0, atol=1e-9), f"{where}: relative speed is not driver minus car ahead"
        gap = traffic[valid, 0]
        assert np.isfinite(gap).all() and (gap >= 0).all(), f"{where}: gap is missing or negative on a valid step"
        valid_steps += int(valid.sum())
        ages.append(age)
    all_ages = np.concatenate(ages) if ages else np.array([np.nan])
    n = len(built.example_ids)
    return {
        "windows_checked": n,
        "traffic_identity_rejections": int(built.rejections["traffic_identity"]),
        "valid_input_steps_checked": valid_steps,
        "valid_step_fraction": valid_steps / (n * INPUT_STEPS) if n else None,
        "windows_with_no_known_car_ahead": windows_without_car,
        "car_ahead_reading_age_s": {
            "median": float(np.median(all_ages)),
            "p95": float(np.percentile(all_ages, 95)),
            "max": float(np.max(all_ages)),
        },
        "gap_m": "from FastF1 calculate_driver_ahead; finite and >= 0 checked, value not recomputed",
    }


def pick_lap(table: pd.DataFrame) -> tuple[str, int] | None:
    """First (driver, lap) with both a kept and a gap-rejected candidate."""

    for (_, _, driver, lap), group in _lap_groups(table).items():
        c = lap_candidates(group["time"].to_numpy(dtype=np.float64))
        if c["span_fresh"].any() and (~c["span_fresh"]).any():
            return str(driver), int(lap)
    return None


def plot_lap(table: pd.DataFrame, driver: str, lap: int, title: str, out_path) -> dict:
    """Plot one kept and (if any) one gap-rejected window from a lap."""

    group = table[(table["driver"] == driver) & (table["lap"] == lap)].sort_values("time", kind="mergesort")
    if group.empty:
        raise ValueError(f"no rows for driver {driver} lap {lap}")
    times = group["time"].to_numpy(dtype=np.float64)
    speed = group["speed"].to_numpy(dtype=np.float64)
    brake = group["brake"].to_numpy(dtype=np.float64)
    c = lap_candidates(times)
    kept = c["cutoffs"][c["span_fresh"]]
    rejected = c["cutoffs"][~c["span_fresh"]]
    examples = []
    if len(kept):
        examples.append(("kept", int(kept[len(kept) // 2])))
    if len(rejected):
        examples.append(("rejected for a gap", int(rejected[0])))

    lap_start = times[0]
    grid_speed = np.where(c["source"] >= 0, speed[np.clip(c["source"], 0, None)], np.nan)
    fig, axes = plt.subplots(len(examples), 1, figsize=(15, 3.6 * len(examples)), squeeze=False)
    for ax, (label, cutoff) in zip(axes[:, 0], examples):
        lo, hi = cutoff + _SPAN[0], cutoff + _SPAN[-1]
        t_lo, t_hi = c["grid"][lo] - 1.5, c["grid"][hi] + 1.5
        raw = (times >= t_lo) & (times <= t_hi)
        ax.plot(times[raw] - lap_start, speed[raw], "o", ms=3.5, color="0.45", label="raw reading")
        span = slice(lo, hi + 1)
        g = c["grid"][span] - lap_start
        ax.plot(g[:INPUT_STEPS], grid_speed[span][:INPUT_STEPS], "s", ms=3, color="tab:blue", label="4 Hz input (newest reading at or before)")
        ax.plot(g[INPUT_STEPS:], grid_speed[span][INPUT_STEPS:], "s", ms=3, color="tab:orange", label="4 Hz target")
        stale = span.start + np.flatnonzero(~c["fresh"][span])
        if len(stale):
            ax.plot(c["grid"][stale] - lap_start, grid_speed[stale], "x", ms=9, mew=2, color="tab:red",
                    label=f"stale: newest reading older than {MAX_AGE_SECONDS:g} s")
        cut_t = c["grid"][cutoff] - lap_start
        ax.axvspan(g[0], cut_t, color="tab:blue", alpha=0.07)
        ax.axvspan(cut_t, g[-1], color="tab:orange", alpha=0.10)
        ax.axvline(cut_t, color="k", lw=1)
        ax.text(cut_t, ax.get_ylim()[1], " cutoff", va="top", fontsize=9)
        braking = brake[raw] > 0
        if braking.any():
            ymin = np.nanmin(speed[raw])
            ax.plot(times[raw][braking] - lap_start, np.full(braking.sum(), ymin - 8), "|", color="tab:red", alpha=0.5, label="brake on (raw)")
        ax.set_xlim(t_lo - lap_start, t_hi - lap_start)
        ax.set_ylabel("Speed (km/h)")
        ax.set_title(f"{label}: cutoff at {cut_t:.2f} s into the lap", fontsize=10, loc="left")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    axes[-1, 0].set_xlabel("Time since the lap's first reading (s)")
    fig.suptitle(f"{title}: window alignment (historical replay)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return {"driver": driver, "lap": lap, "examples": [{"kind": k, "cutoff_s_into_lap": float(c["grid"][i] - lap_start)} for k, i in examples]}


def _cached_session(circuit: str, season: int):
    """The race session from the FastF1 cache, for raw car readings."""

    import fastf1

    from src.f1_forecasting.download import CACHE_DIR, _find_event, _load_session
    from src.f1_forecasting.laps import refuse_test_season
    from src.f1_forecasting.manifest import CIRCUIT_EVENTS, SESSION

    refuse_test_season(season)
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
    fastf1.Cache.offline_mode(True)
    fastf1.set_log_level("WARNING")
    event = _find_event(season, **CIRCUIT_EVENTS[circuit])
    session = fastf1.get_session(season, int(event["RoundNumber"]), SESSION)
    _load_session(session)
    return session


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", required=True, choices=CANONICAL_CIRCUITS)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--driver", default=None)
    parser.add_argument("--lap", type=int, default=None)
    parser.add_argument(
        "--car-ahead",
        action="store_true",
        help="also check every traffic-aware window's car-ahead channels against raw readings",
    )
    args = parser.parse_args(argv)
    if (args.driver is None) != (args.lap is None):
        parser.error("give --driver and --lap together, or neither")

    from src.f1_forecasting.laps import load_race_lap_table

    table, _ = load_race_lap_table(args.circuit, args.season, traffic=args.car_ahead)
    report = {"circuit": args.circuit, "season": args.season}
    if args.car_ahead:
        from src.f1_forecasting.window_audit import driver_only_table

        report["car_ahead"] = verify_car_ahead(table, raw_cars_from_session(_cached_session(args.circuit, args.season)))
        table = driver_only_table(table)
    report["alignment"] = verify_alignment(table)
    if args.driver is None:
        picked = pick_lap(table)
        if picked is None:
            print("no lap has both a kept and a gap-rejected window; pass --driver and --lap")
            return 1
        driver, lap = picked
    else:
        driver, lap = args.driver, args.lap
    out_dir = ROOT / "results" / args.circuit.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"window_alignment_{args.season}_{driver}_lap{lap}.png"
    report["plot"] = plot_lap(table, driver, lap, f"{args.circuit} {args.season} race, {driver} lap {lap}", png)
    report["plot"]["file"] = png.name
    js = out_dir / f"window_alignment_{args.season}.json"
    js.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    a = report["alignment"]
    print(f"checked {a['windows_checked']} kept windows against raw readings: max difference {a['max_abs_difference']:.3g}")
    print(f"independent gap rejections {a['independent_gap_rejections']} = build_windows {a['build_windows_rejections']['gap']}")
    print(f"first target step copied from a reading at or before the cutoff: {a['first_target_step_copied_fraction']:.1%}")
    if "car_ahead" in report:
        c = report["car_ahead"]
        print(
            f"car ahead: checked {c['valid_input_steps_checked']} valid input steps in {c['windows_checked']} "
            f"traffic-aware windows against raw readings; reading age median {c['car_ahead_reading_age_s']['median']:.3f} s, "
            f"max {c['car_ahead_reading_age_s']['max']:.3f} s"
        )
    print(f"saved {png.relative_to(ROOT)} and {js.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
