"""Plot a circuit layout coloured by speed, plus speed/throttle/brake traces for one race lap.

Run from the repository root:

    .venv/bin/python -m src.f1_forecasting.plot_circuit --circuit Monza --season 2023 --driver VER

Saves results/<circuit>/<circuit>_<season>_R_<driver>.png (race session only).
"""

from __future__ import annotations

import argparse
import sys

import fastf1
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.f1_forecasting.download import CACHE_DIR, ROOT, _find_event, _load_session
from src.f1_forecasting.evaluate import CANONICAL_CIRCUITS
from src.f1_forecasting.manifest import CIRCUIT_EVENTS, SESSION, missing_parts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--circuit", required=True, choices=CANONICAL_CIRCUITS)
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--driver", default=None, help="three-letter code; default: fastest lap overall")
    args = p.parse_args(argv)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
    fastf1.set_log_level("WARNING")

    event = _find_event(args.season, **CIRCUIT_EVENTS[args.circuit])
    session = fastf1.get_session(args.season, int(event["RoundNumber"]), SESSION)
    _load_session(session)
    if missing := missing_parts(session):
        print(f"race did not load (missing {', '.join(missing)}); see README for F1 account setup")
        return 1

    laps = session.laps.pick_drivers(args.driver) if args.driver else session.laps
    lap = laps.pick_fastest()
    tel = lap.get_telemetry()  # car data merged with position data
    driver = lap["Driver"]

    fig, (ax_map, ax_tr) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.4]})
    sc = ax_map.scatter(tel["X"], tel["Y"], c=tel["Speed"], cmap="viridis", s=4)
    ax_map.set_aspect("equal")
    ax_map.axis("off")
    ax_map.set_title(f"{args.circuit} {args.season} race: {driver} fastest lap")
    fig.colorbar(sc, ax=ax_map, label="Speed (km/h)", shrink=0.7)

    t = tel["Time"].dt.total_seconds()
    ax_tr.plot(t, tel["Speed"], label="Speed (km/h)", color="tab:blue")
    ax_tr.set_xlabel("Lap time (s)")
    ax_tr.set_ylabel("Speed (km/h)")
    ax2 = ax_tr.twinx()
    ax2.plot(t, tel["Throttle"], color="tab:green", alpha=0.6, label="Throttle (%)")
    ax2.fill_between(t, 0, tel["Brake"].astype(float) * 100, color="tab:red", alpha=0.25, label="Brake")
    ax2.set_ylabel("Throttle % / Brake")
    lines = ax_tr.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax_tr.legend(lines, [line.get_label() for line in lines], loc="lower right")
    ax_tr.set_title("Speed, throttle and brake (historical replay)")

    out = ROOT / "results" / args.circuit.lower() / f"{args.circuit.lower()}_{args.season}_{SESSION}_{driver}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"Saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
