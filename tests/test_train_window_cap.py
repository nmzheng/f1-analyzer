"""Training-window cap: balanced, deterministic, independent of the training seed."""

from collections import Counter

import numpy as np

from src.f1_forecasting.train import _water_fill, run_environment, select_training_windows
from src.f1_forecasting.windows import ExampleId


def _ids(counts):
    rows = []
    for (weekend, driver), n in counts.items():
        rows.extend(ExampleId(weekend, "R", driver, 1, float(t)) for t in range(n))
    return rows


def test_water_fill_gives_small_groups_everything_and_splits_the_rest():
    assert _water_fill({"a": 10, "b": 100, "c": 100}, 110) == {"a": 10, "b": 50, "c": 50}
    assert sum(_water_fill({"a": 7, "b": 9, "c": 11}, 20).values()) == 20


def test_cap_balances_weekends_then_drivers():
    ids = _ids({("w22", "AAA"): 500, ("w22", "BBB"): 20, ("w23", "AAA"): 300, ("w23", "CCC"): 300})
    keep = select_training_windows(ids, 400)
    assert keep.size == 400
    assert np.all(np.diff(keep) > 0)
    groups = Counter((ids[i].weekend, ids[i].driver) for i in keep)
    assert groups[("w22", "BBB")] == 20
    assert groups[("w22", "AAA")] == 180
    assert groups[("w23", "AAA")] == groups[("w23", "CCC")] == 100


def test_cap_is_deterministic_and_noop_when_under_cap():
    ids = _ids({("w22", "AAA"): 300, ("w23", "AAA"): 300})
    assert np.array_equal(select_training_windows(ids, 250), select_training_windows(ids, 250))
    assert np.array_equal(select_training_windows(ids, 1000), np.arange(600))


def test_run_environment_names_versions_and_hardware():
    env = run_environment()
    for key in ("python", "torch", "numpy", "pandas", "fastf1", "platform", "cpu", "device"):
        assert env[key]


def test_window_selection_file_round_trips(tmp_path):
    import gzip
    import hashlib

    from src.f1_forecasting.train import _write_window_selection

    path = tmp_path / "ids.csv.gz"
    digest = _write_window_selection(path, _ids({("w22", "AAA"): 3}))
    body = gzip.open(path, "rb").read()
    assert hashlib.sha256(body).hexdigest() == digest
    assert body.decode().splitlines()[1] == "w22,R,AAA,1,0.000"


def test_phase_labels_use_the_observed_change_over_the_horizon():
    from src.f1_forecasting.failure_analysis import phase_labels

    last = np.array([200.0, 200.0, 200.0, 200.0])
    targets = np.array([
        [195.0] * 8,                                         # within 10 km/h
        [205.0] * 7 + [189.0],                               # ends in a drop
        [200.0] * 7 + [211.0],                               # only rises
        [185.0, 170.0, 170.0, 180.0, 190.0, 200.0, 205.0, 202.0],  # dips, then recovers
    ])
    assert phase_labels(last, targets).tolist() == ["steady", "braking", "accelerating", "braking"]


def test_dirty_runs_save_a_source_snapshot_matching_the_record(tmp_path):
    import hashlib
    import tarfile

    from src.f1_forecasting.train import _git_state, write_source_snapshot

    state = _git_state()
    if not state["git_dirty"]:
        return
    path = tmp_path / "snap.tar.gz"
    write_source_snapshot(path)
    with tarfile.open(path) as tar:
        diff = tar.extractfile("git_diff_HEAD.patch").read()
        names = tar.getnames()
    assert hashlib.sha256(diff).hexdigest() == state["git_diff_sha256"]
    assert "base_commit.txt" in names
