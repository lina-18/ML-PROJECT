"""Tests for the API and for the guard of the final evaluation (Milestone 7).

Uses small models fitted on 2,000 TRAINING rows in a temporary folder: the test set is never read,
and the real models/ folder and the real lock file are not touched.

Run from the project root:  python -m tests.test_api
(plain asserts, no extra test library needed)
"""
from __future__ import annotations

import importlib
import json
import os
import tempfile
from pathlib import Path

import joblib

from src import config
from src.data import load_train
from src.evaluation import get_xy
from src.pipeline import build_model


def _small_artifacts(folder: Path) -> None:
    from src.final_evaluation import _reference_stats
    train = load_train().sample(2000, random_state=config.RANDOM_STATE)
    X, y, _ = get_xy(train)
    Xb, yb, _ = get_xy(train, task="binary")
    joblib.dump(build_model("lgbm", n_estimators=50).fit(X, y), folder / "final_regressor.joblib")
    joblib.dump(build_model("lgbm_clf", n_estimators=50).fit(Xb, yb), folder / "final_classifier.joblib")
    meta = {"created": "test", "threshold": 0.6, "reference": _reference_stats(train)}
    (folder / "metadata.json").write_text(json.dumps(meta, default=float), encoding="utf-8")


def test_api() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        _small_artifacts(Path(tmp))
        os.environ["WINE_MODEL_DIR"] = tmp
        import api.main as api_main
        api_main = importlib.reload(api_main)
        from fastapi.testclient import TestClient
        client = TestClient(api_main.app)

        assert client.get("/health").json()["status"] == "ok"

        full = {"country": "France", "province": "Bordeaux", "region_1": "Pauillac", "region_2": None,
                "variety": "Bordeaux-style Red Blend", "winery": "Unknown Winery XYZ", "designation": None,
                "price": 85.0, "vintage": 2012}
        r = client.post("/predict", json=full)
        assert r.status_code == 200, r.text
        out = r.json()
        assert 80 <= out["predicted_points"] <= 100
        assert 0 <= out["probability_90_plus"] <= 1
        assert out["outstanding"] == (out["probability_90_plus"] >= 0.6)
        assert any("winery" in w for w in out["warnings"]), out["warnings"]

        # all fields missing: still a prediction, with a warning about the price
        r = client.post("/predict", json={})
        assert r.status_code == 200 and any("price missing" in w for w in r.json()["warnings"])

        # leakage columns are refused (extra="forbid"), invalid values too
        assert client.post("/predict", json=full | {"description": "great wine"}).status_code == 422
        assert client.post("/predict", json=full | {"taster_name": "Taster_A"}).status_code == 422
        assert client.post("/predict", json=full | {"price": -5}).status_code == 422
        api_main.load_artifacts.cache_clear()
    print("API tests passed")


def test_final_evaluation_guard() -> None:
    from src import final_evaluation
    real_lock = config.FINAL_LOCK_FILE
    with tempfile.TemporaryDirectory() as tmp:
        try:
            config.FINAL_LOCK_FILE = Path(tmp) / "lock.json"
            for phrase in ("", "yes", config.FINAL_CONFIRM_PHRASE.lower()):
                try:
                    final_evaluation.run(phrase, verbose=False)
                    raise AssertionError("run() accepted a wrong confirmation phrase")
                except PermissionError:
                    pass
            config.FINAL_LOCK_FILE.write_text('{"status": "started"}', encoding="utf-8")
            try:
                final_evaluation.run(config.FINAL_CONFIRM_PHRASE, verbose=False)
                raise AssertionError("run() started although the lock file exists")
            except RuntimeError:
                pass
        finally:
            config.FINAL_LOCK_FILE = real_lock
    assert not real_lock.exists() or json.loads(real_lock.read_text())["status"] == "done"
    print("final evaluation guard tests passed (test set not read)")


if __name__ == "__main__":
    test_final_evaluation_guard()
    test_api()
