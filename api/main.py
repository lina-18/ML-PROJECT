"""Prediction API (Milestone 7).

Serves the models saved by `src/final_evaluation.py` (models/ is git-ignored).

Run:   uvicorn api.main:app --reload        (from the project root)
Docs:  http://127.0.0.1:8000/docs

Input: the pre-review information only (origin, variety, winery, designation, price, vintage).
The review text and the critic's name are not accepted: they are not available before the review
and are excluded from the model (brief §4.1–4.2).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
# MODEL_DIR can be overridden (tests use a temporary folder with small models)
MODEL_DIR = Path(os.environ.get("WINE_MODEL_DIR", ROOT / "models"))
CATEGORICAL = ["country", "province", "region_1", "region_2", "variety", "winery", "designation"]
SCORE_MIN, SCORE_MAX = 80, 100   # WineEnthusiast only publishes reviews scored 80-100


class WineInput(BaseModel):
    model_config = ConfigDict(extra="forbid",   # e.g. "description" or "taster_name" are rejected
                              json_schema_extra={"example": {
                                  "country": "France", "province": "Bordeaux", "region_1": "Pauillac",
                                  "region_2": None, "variety": "Bordeaux-style Red Blend",
                                  "winery": "Château Example", "designation": None,
                                  "price": 85.0, "vintage": 2012}})
    country: str | None = None
    province: str | None = None
    region_1: str | None = None
    region_2: str | None = None
    variety: str | None = None
    winery: str | None = None
    designation: str | None = None
    price: float | None = Field(None, gt=0, le=10_000, description="price in USD; null if unknown")
    vintage: int | None = Field(None, ge=1900, le=2030, description="vintage year; null for non-vintage")


class Prediction(BaseModel):
    predicted_points: float
    probability_90_plus: float
    outstanding: bool
    threshold: float
    warnings: list[str]
    model_created: str


@lru_cache(maxsize=1)
def load_artifacts():
    try:
        reg = joblib.load(MODEL_DIR / "final_regressor.joblib")
        clf = joblib.load(MODEL_DIR / "final_classifier.joblib")
        meta = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise HTTPException(503, f"Model not available ({e.filename}); run src/final_evaluation.py first.")
    known = {c: set(v) for c, v in meta["reference"]["known_categories"].items()}
    return reg, clf, meta, known


def input_warnings(wine: WineInput, meta: dict, known: dict) -> list[str]:
    """Simple checks of the input against the training data (also logged for monitoring)."""
    out = []
    ref = meta["reference"]
    if wine.price is None:
        out.append("price missing: predictions are less precise without a price")
    else:
        q = ref["price_quantiles"]
        if not q["0.01"] <= wine.price <= q["0.99"]:
            out.append(f"price outside the 1–99 % range seen in training ({q['0.01']:.0f}–{q['0.99']:.0f} USD)")
    for col in ("country", "variety", "winery"):
        val = getattr(wine, col)
        if val is not None and val not in known.get(col, set()):
            out.append(f"{col} '{val}' not seen in training: the model uses the average for this field")
    if wine.vintage is not None and wine.vintage > ref["vintage_range"][1]:
        out.append("vintage more recent than any vintage seen in training")
    return out


app = FastAPI(title="Wine critic score — pre-review estimate",
              description="Expected WineEnthusiast score (80–100) and probability of 90+, from pre-review "
                          "information only. Student project (Master's ML course).",
              version="1.0")


@app.get("/health")
def health():
    reg, clf, meta, _ = load_artifacts()
    return {"status": "ok", "model_created": meta["created"], "threshold": meta["threshold"]}


@app.post("/predict", response_model=Prediction)
def predict(wine: WineInput):
    reg, clf, meta, known = load_artifacts()
    row = wine.model_dump()
    X = pd.DataFrame([{c: row[c] for c in CATEGORICAL} | {"price": row["price"], "vintage": row["vintage"]}])
    X[CATEGORICAL] = X[CATEGORICAL].astype(object)
    X[["price", "vintage"]] = X[["price", "vintage"]].astype(float)
    points = float(np.clip(reg.predict(X)[0], SCORE_MIN, SCORE_MAX))
    proba = float(clf.predict_proba(X)[0, 1])
    thr = float(meta["threshold"])
    return Prediction(predicted_points=round(points, 2), probability_90_plus=round(proba, 4),
                      outstanding=proba >= thr, threshold=thr, warnings=input_warnings(wine, meta, known),
                      model_created=meta["created"])
