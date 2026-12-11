"""The local replay page stays off the test season and returns one window."""

import json
from http.client import HTTPConnection

import numpy as np
import pytest

from src.f1_forecasting.demo import (
    DemoHandler,
    demo_seasons,
    race_options,
    replay_payload,
    results_summary,
)
from src.f1_forecasting.model import TRAFFIC_AWARE_CHANNELS
from src.f1_forecasting.windows import ExampleId, ForecastWindows
from http.server import ThreadingHTTPServer
import threading


def test_demo_seasons_leave_out_2025():
    seasons = [row["season"] for row in demo_seasons()]
    assert seasons == [2022, 2023, 2024]
    assert 2025 not in seasons


def test_results_summary_is_validation_only():
    summary = results_summary()
    assert summary["test_scored"] is False
    assert summary["traffic_aware_mae_kmh"] == pytest.approx(4.006221786486411)
    assert summary["driver_only_shared_mae_kmh"] == pytest.approx(4.151287486001244)
    assert summary["persistence_mae_kmh"] == pytest.approx(21.710953172016048)
    assert "2025" in summary["note"]


def _windows() -> ForecastWindows:
    inputs = np.zeros((2, 40, len(TRAFFIC_AWARE_CHANNELS)), dtype=np.float64)
    inputs[0, :, 0] = np.linspace(100, 139, 40)
    inputs[1, :, 0] = np.linspace(150, 189, 40)
    inputs[:, :, TRAFFIC_AWARE_CHANNELS.index("car_ahead_valid")] = 1
    inputs[:, -1, TRAFFIC_AWARE_CHANNELS.index("distance_to_car_ahead")] = 25
    targets = np.vstack(
        [
            np.linspace(140, 147, 8),
            np.linspace(190, 197, 8),
        ]
    )
    examples = (
        ExampleId("2024_silverstone", "R", "VER", 3, 20.0),
        ExampleId("2024_silverstone", "R", "VER", 3, 30.0),
    )
    return ForecastWindows(
        inputs,
        targets,
        examples,
        TRAFFIC_AWARE_CHANNELS,
        {"gap": 0, "pit": 0, "traffic_identity": 0, "missing": 0},
    )


def test_replay_uses_the_chosen_lap_window():
    windows = _windows()
    assert race_options(windows)["laps"]["VER"] == [3]
    payload = replay_payload(
        windows,
        "VER",
        3,
        0,
        lambda window: np.arange(8, dtype=np.float64),
        lambda window: np.arange(8, dtype=np.float64) + 1,
    )
    assert payload["window_index"] == 0
    assert payload["window_count"] == 2
    assert payload["history_speed_kmh"][0] == pytest.approx(100)
    assert payload["actual_speed_kmh"][0] == pytest.approx(140)
    assert payload["driver_only_speed_kmh"][0] == pytest.approx(0)
    assert payload["traffic_aware_speed_kmh"][0] == pytest.approx(1)
    assert payload["gap_m_at_cutoff"] == pytest.approx(25)
    assert [row["label"] for row in payload["horizons"]] == ["0.5 s", "1 s", "2 s"]
    with pytest.raises(KeyError):
        replay_payload(windows, "HAM", 3, None, lambda window: window, lambda window: window)


def test_results_route_does_not_require_a_race_load():
    server = ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", "/api/results")
        response = connection.getresponse()
        body = json.loads(response.read().decode("utf-8"))
        assert response.status == 200
        assert body["results"]["test_scored"] is False
        assert [row["season"] for row in body["seasons"]] == [2022, 2023, 2024]
        connection.request("POST", "/api/race", body=json.dumps({"season": 2025}))
        refused = connection.getresponse()
        refused.read()
        assert refused.status == 400
    finally:
        server.shutdown()
        server.server_close()
