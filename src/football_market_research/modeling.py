"""Leakage-controlled model utilities for Stage 7."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .residual_model import mean_brier, one_hot_results

TRAIN_END = pd.Timestamp("2021-07-01")
VAL_END = pd.Timestamp("2022-07-01")
MARKET_COLUMNS = ["implied_home", "implied_draw", "implied_away"]

FEATURE_SETS = {
    "goals_5": [
        "home_goals_for_5",
        "home_goals_against_5",
        "away_goals_for_5",
        "away_goals_against_5",
        "home_points_5",
        "away_points_5",
    ],
    "goals_10": [
        "home_goals_for_10",
        "home_goals_against_10",
        "away_goals_for_10",
        "away_goals_against_10",
        "home_points_10",
        "away_points_10",
    ],
    "process_10": [
        "home_goals_for_10",
        "home_goals_against_10",
        "away_goals_for_10",
        "away_goals_against_10",
        "home_shots_for_10",
        "home_shots_against_10",
        "away_shots_for_10",
        "away_shots_against_10",
        "home_sot_for_10",
        "home_sot_against_10",
        "away_sot_for_10",
        "away_sot_against_10",
        "home_corners_for_10",
        "away_corners_for_10",
        "home_finishing_10",
        "away_finishing_10",
        "home_save_leak_10",
        "away_save_leak_10",
        "home_shot_dominance_10",
        "away_shot_dominance_10",
        "home_result_process_gap_10",
        "away_result_process_gap_10",
    ],
    "full_context": [
        "home_goals_for_5",
        "home_goals_against_5",
        "away_goals_for_5",
        "away_goals_against_5",
        "home_goals_for_10",
        "home_goals_against_10",
        "away_goals_for_10",
        "away_goals_against_10",
        "home_shots_for_10",
        "home_shots_against_10",
        "away_shots_for_10",
        "away_shots_against_10",
        "home_sot_for_10",
        "home_sot_against_10",
        "away_sot_for_10",
        "away_sot_against_10",
        "home_corners_for_10",
        "away_corners_for_10",
        "home_finishing_10",
        "away_finishing_10",
        "home_save_leak_10",
        "away_save_leak_10",
        "home_shot_dominance_10",
        "away_shot_dominance_10",
        "home_result_process_gap_10",
        "away_result_process_gap_10",
        "referee_cards_10",
        "referee_fouls_10",
        "home_promoted_early",
        "away_promoted_early",
        "home_season_games",
        "away_season_games",
        "market_entropy",
        "b365_overround",
        "p_over_25",
        "asian_line",
        "home_price_spread",
        "draw_price_spread",
        "away_price_spread",
    ],
}


@dataclass
class OffsetModel:
    beta: np.ndarray
    means: np.ndarray
    scales: np.ndarray


def softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def temperature_scale(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probabilities, 1e-10, 1.0)) / temperature
    return softmax(logits)


def blend_with_market(
    model_probabilities: np.ndarray,
    market_probabilities: np.ndarray,
    model_weight: float,
) -> np.ndarray:
    result = model_weight * np.asarray(model_probabilities) + (
        1.0 - model_weight
    ) * np.asarray(market_probabilities)
    return result / result.sum(axis=1, keepdims=True)


def make_estimator(name: str, random_state: int = 42):
    if name == "logistic":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=0.2,
                        max_iter=1500,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "hist_gbm":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.035,
                        max_iter=180,
                        max_leaf_nodes=15,
                        min_samples_leaf=45,
                        l2_regularization=2.0,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "gradient_boosting":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=140,
                        learning_rate=0.035,
                        max_depth=2,
                        min_samples_leaf=35,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "random_forest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=350,
                        max_depth=8,
                        min_samples_leaf=25,
                        max_features=0.7,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "extra_trees":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=350,
                        max_depth=10,
                        min_samples_leaf=20,
                        max_features=0.8,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "mlp":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(48, 20),
                        alpha=0.02,
                        learning_rate_init=0.001,
                        max_iter=220,
                        early_stopping=False,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    raise KeyError(f"Unknown estimator: {name}")


def expanding_splits(frame: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    dates = pd.to_datetime(frame["date"])
    boundaries = [
        ("2015-07-01", "2017-07-01"),
        ("2017-07-01", "2019-07-01"),
        ("2019-07-01", "2020-07-01"),
        ("2020-07-01", "2021-07-01"),
    ]
    splits = []
    for start, end in boundaries:
        fit = np.flatnonzero(dates < pd.Timestamp(start))
        score = np.flatnonzero(
            (dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(end))
        )
        if len(fit) >= 1000 and len(score) >= 500:
            splits.append((fit, score))
    if len(splits) < 3:
        raise ValueError("Insufficient history for expanding time-series CV")
    return splits


def fit_offset_model(
    frame: pd.DataFrame,
    feature_columns: list[str],
    l2: float,
) -> OffsetModel:
    x_frame = frame[feature_columns].replace([np.inf, -np.inf], np.nan)
    means = x_frame.mean().fillna(0.0).to_numpy(float)
    scales = x_frame.std(ddof=0).replace(0.0, 1.0).fillna(1.0).to_numpy(float)
    x = np.nan_to_num((x_frame.to_numpy(float) - means) / scales)
    market = frame[MARKET_COLUMNS].to_numpy(float)
    y = one_hot_results(frame)
    n_features = x.shape[1]
    base_logits = np.log(np.clip(market, 1e-10, 1.0))

    def objective(flat: np.ndarray):
        beta = flat.reshape(n_features, 3)
        probabilities = softmax(base_logits + x @ beta)
        loss = -np.mean(np.sum(y * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1))
        loss += 0.5 * l2 * np.sum(beta * beta)
        gradient = x.T @ (probabilities - y) / len(x) + l2 * beta
        return float(loss), gradient.ravel()

    result = minimize(
        objective,
        np.zeros(n_features * 3),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 400, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return OffsetModel(result.x.reshape(n_features, 3), means, scales)


def predict_offset(
    model: OffsetModel,
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> np.ndarray:
    values = frame[feature_columns].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    x = np.nan_to_num((values - model.means) / model.scales)
    base = np.log(np.clip(frame[MARKET_COLUMNS].to_numpy(float), 1e-10, 1.0))
    return softmax(base + x @ model.beta)


def fit_predict_config(
    fit: pd.DataFrame,
    score: pd.DataFrame,
    config: dict,
) -> np.ndarray:
    columns = FEATURE_SETS[config["feature_set"]]
    if config["model"] == "market_offset":
        model = fit_offset_model(fit, columns, float(config["l2"]))
        raw = predict_offset(model, score, columns)
    else:
        model = clone(make_estimator(config["model"]))
        model.fit(fit[columns], fit["result"])
        raw = model.predict_proba(score[columns])
        class_order = list(model.classes_)
        raw = raw[:, [class_order.index(value) for value in ("H", "D", "A")]]
    calibrated = temperature_scale(raw, float(config["temperature"]))
    return blend_with_market(
        calibrated,
        score[MARKET_COLUMNS].to_numpy(float),
        float(config["model_weight"]),
    )


def score_probabilities(frame: pd.DataFrame, probabilities: np.ndarray) -> dict:
    market = frame[MARKET_COLUMNS].to_numpy(float)
    y = one_hot_results(frame)
    market_brier = mean_brier(y, market)
    model_brier = mean_brier(y, probabilities)
    return {
        "n": int(len(frame)),
        "market_brier": market_brier,
        "model_brier": model_brier,
        "improvement": market_brier - model_brier,
    }
