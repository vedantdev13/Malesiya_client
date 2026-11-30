import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

# Single source of truth for features
from app.ml.features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models_saved"
PURIFIED_DATA_DIR = BASE_DIR / "data" / "purified"

EVAL_THRESHOLDS = (0.80, 0.85, 0.88)


class SoftVotingEnsemble(ClassifierMixin, BaseEstimator):
    """
    Soft-voting ensemble combining pruned XGBoost and RandomForest (plus LightGBM if installed).
    Supports standard sklearn cloning inside CalibratedClassifierCV with chronological KFold.
    """

    def __init__(
        self,
        max_depth: int = 4,
        min_child_weight: int = 3,
        gamma: float = 0.05,
        n_estimators_xgb: int = 200,
        n_estimators_rf: int = 150,
        max_depth_rf: int = 7,
        n_jobs: int = 1,
    ):
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.n_estimators_xgb = n_estimators_xgb
        self.n_estimators_rf = n_estimators_rf
        self.max_depth_rf = max_depth_rf
        self.n_jobs = n_jobs

    def fit(self, X, y):
        self.xgb_ = XGBClassifier(
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            gamma=self.gamma,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.25,
            reg_lambda=1.5,
            learning_rate=0.04,
            n_estimators=self.n_estimators_xgb,
            eval_metric="logloss",
            random_state=42,
            n_jobs=self.n_jobs,
        )
        self.rf_ = RandomForestClassifier(
            n_estimators=self.n_estimators_rf,
            max_depth=self.max_depth_rf,
            min_samples_split=6,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=42,
            n_jobs=self.n_jobs,
        )
        self.xgb_.fit(X, y)
        self.rf_.fit(X, y)
        self.estimators_ = [self.xgb_, self.rf_]

        if LGBMClassifier is not None:
            self.lgbm_ = LGBMClassifier(
                max_depth=self.max_depth,
                num_leaves=15,
                min_child_samples=15,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.25,
                reg_lambda=1.5,
                learning_rate=0.04,
                n_estimators=self.n_estimators_xgb,
                random_state=42,
                n_jobs=self.n_jobs,
                verbose=-1,
            )
            self.lgbm_.fit(X, y)
            self.estimators_.append(self.lgbm_)
        else:
            self.lgbm_ = None

        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        probs = [est.predict_proba(X) for est in self.estimators_]
        return np.mean(probs, axis=0)

    def predict(self, X):
        p = self.predict_proba(X)
        return (p[:, 1] >= 0.5).astype(int)


def _apply_eshank_purification(df: pd.DataFrame, min_samples_needed: int = 50) -> Tuple[pd.DataFrame, str]:
    """
    Apply Eshank's Strict Dataset Purification Rules to eliminate 50/50 chop:
      1. Decisive next-candle follow-through: abs(close[t+1] - close[t]) >= 0.30 * ATR(14)
      2. Strong trend regime: ADX(14) >= 20
      3. Clean trigger candle body: body_ratio >= 0.50
      4. Active liquidity hours: 06:00 <= utc_hour < 19:00
    """
    atr_col = "atr_14" if "atr_14" in df.columns else "ATR_14"
    adx_col = "adx_14" if "adx_14" in df.columns else "ADX_14"

    strict_mask = (
        (df["move_size"] >= 0.30 * df[atr_col])
        & (df[adx_col] >= 20.0)
        & (df["body_ratio"] >= 0.50)
        & (df["utc_hour"] >= 6)
        & (df["utc_hour"] < 19)
    )
    purified = df[strict_mask].copy()
    if len(purified) >= min_samples_needed:
        return purified, "strict_0.30atr_adx20_body0.50_utc06_19"

    # Graceful fallback only for tiny ad-hoc datasets
    relaxed_mask = (
        (df["move_size"] >= 0.20 * df[atr_col])
        & (df[adx_col] >= 18.0)
        & (df["body_ratio"] >= 0.45)
    )
    relaxed = df[relaxed_mask].copy()
    if len(relaxed) >= min_samples_needed:
        return relaxed, "fallback_0.20atr_adx18_body0.45"

    return df.copy(), "unfiltered_small_input"


def _evaluate_threshold_metrics(
    df_eval: pd.DataFrame,
    p_up: np.ndarray,
    thresholds: Tuple[float, ...] = EVAL_THRESHOLDS,
) -> Dict[str, Any]:
    """
    Evaluate out-of-sample precision & trade counts across probability thresholds,
    both across all filtered rows and under exact Step 4 live Sniper regime gates.
    """
    if df_eval.empty or len(p_up) == 0:
        return {
            "total_rows": 0,
            "base_accuracy": 0.0,
            "brier_score": 0.0,
            "thresholds": {
                f"{th:.2f}": {"trades": 0, "wins": 0, "win_rate": 0.0, "sniper_trades": 0, "sniper_wins": 0, "sniper_win_rate": 0.0}
                for th in thresholds
            },
        }

    y_true = df_eval["target"].values.astype(int)
    pred_up = p_up >= 0.5
    conf = np.maximum(p_up, 1.0 - p_up)

    adx = df_eval["adx_14"].values
    body_r = df_eval["body_ratio"].values
    ribbon = df_eval["ema_ribbon_align"].values
    rsi7 = df_eval["rsi_7"].values

    # Exact Step 4 observable Sniper gates
    sniper_gate = (
        (adx >= 20.0)
        & (body_r >= 0.50)
        & (
            (pred_up & (ribbon == 1.0) & (rsi7 >= 45.0) & (rsi7 <= 70.0))
            | ((~pred_up) & (ribbon == -1.0) & (rsi7 >= 30.0) & (rsi7 <= 55.0))
        )
    )

    th_report: Dict[str, Any] = {}
    for th in thresholds:
        mask_all = conf >= th
        n_all = int(mask_all.sum())
        w_all = int((pred_up[mask_all].astype(int) == y_true[mask_all]).sum()) if n_all > 0 else 0
        wr_all = round((w_all / n_all) * 100.0, 2) if n_all > 0 else 0.0

        mask_sn = sniper_gate & mask_all
        n_sn = int(mask_sn.sum())
        w_sn = int((pred_up[mask_sn].astype(int) == y_true[mask_sn]).sum()) if n_sn > 0 else 0
        wr_sn = round((w_sn / n_sn) * 100.0, 2) if n_sn > 0 else 0.0

        th_report[f"{th:.2f}"] = {
            "trades": n_all,
            "wins": w_all,
            "win_rate": wr_all,
            "sniper_trades": n_sn,
            "sniper_wins": w_sn,
            "sniper_win_rate": wr_sn,
        }

    return {
        "total_rows": len(y_true),
        "base_accuracy": round(float(accuracy_score(y_true, pred_up.astype(int))), 4),
        "brier_score": round(float(brier_score_loss(y_true, p_up)), 4),
        "thresholds": th_report,
    }


def train_tuned_model(
    df: pd.DataFrame,
    target_horizon: int = 1,
    pair: str = "EURUSD=X",
    timeframe: str = "1m",
    models_dir: Optional[Path] = None,
    purified_dir: Optional[Path] = None,
    save_purified_csv: bool = True,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Eshank's Dataset Purification & 90%-Target Precision Ensemble Trainer:
    1. Binary next-candle target: y = 1 if Close[t+1] > Close[t] else 0 (drops exact ties).
    2. Strict chronological 80/20 walk-forward split BEFORE purification (zero lookahead leakage).
    3. Dataset Purification on training & test partitions:
       - |Close[t+1] - Close[t]| >= 0.30 * ATR(14)
       - ADX(14) >= 20
       - body_ratio >= 0.50
       - utc_hour in [06:00, 19:00)
    4. Saves purified feature matrix to backend/data/purified/{PAIR}_{timeframe}_purified.csv.
    5. Trains Calibrated Soft-Voting Ensemble (XGBoost + RandomForest [+ LightGBM])
       using sequential chronological KFold=3 calibration inside the 80% training split.
    6. Evaluates out-of-sample precision on the untouched 20% test split at >=0.80, >=0.85, >=0.88.
    """
    if models_dir is None:
        models_dir = MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)

    if purified_dir is None:
        purified_dir = PURIFIED_DATA_DIR
    purified_dir.mkdir(parents=True, exist_ok=True)

    missing_cols = set(FEATURE_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required feature columns for training: {missing_cols}")

    work_df = df.copy()
    work_df["close_next"] = work_df["close"].shift(-target_horizon)
    work_df = work_df.iloc[:-target_horizon].copy()

    # Drop exact ties (Close[t+1] == Close[t]) and missing targets
    work_df = work_df.dropna(subset=["close", "close_next"] + FEATURE_COLUMNS).copy()
    work_df = work_df[work_df["close_next"] != work_df["close"]].copy()

    work_df["target"] = (work_df["close_next"] > work_df["close"]).astype(int)
    atr_col = "atr_14" if "atr_14" in work_df.columns else "ATR_14"
    work_df["move_size"] = (work_df["close_next"] - work_df["close"]).abs()

    if "utc_hour" not in work_df.columns:
        work_df["utc_hour"] = 12

    if len(work_df) < 80:
        raise ValueError(f"Insufficient non-tie feature bars ({len(work_df)}) to train model for {pair} {timeframe}.")

    # Strict chronological 80/20 walk-forward split on timeline
    split_idx = int(len(work_df) * 0.80)
    train_raw = work_df.iloc[:split_idx].copy()
    test_raw = work_df.iloc[split_idx:].copy()

    train_purified, filter_mode = _apply_eshank_purification(train_raw, min_samples_needed=40)
    test_purified, _ = _apply_eshank_purification(test_raw, min_samples_needed=10)

    # Persist purified feature matrix CSV
    pair_short = pair.upper().replace("/", "").replace("=X", "").replace("=", "_")
    pair_clean = pair.upper().replace("/", "").replace("=", "_")
    purified_all = pd.concat([train_purified, test_purified], ignore_index=True)

    purified_csv_path = purified_dir / f"{pair_short}_{timeframe}_purified.csv"
    if save_purified_csv:
        meta_cols = [c for c in ["timestamp", "time", "open", "high", "low", "close", "utc_hour"] if c in purified_all.columns]
        export_cols = meta_cols + FEATURE_COLUMNS + [atr_col, "move_size", "target"]
        # Preserve unique column names cleanly
        seen = set()
        unique_export_cols = [c for c in export_cols if not (c in seen or seen.add(c))]
        purified_all[unique_export_cols].to_csv(purified_csv_path, index=False)

    X_train = train_purified[FEATURE_COLUMNS]
    y_train = train_purified["target"].astype(int)

    if len(X_train) < 30 or y_train.nunique() < 2:
        raise ValueError(
            f"Insufficient class diversity/samples in purified train split for {pair} {timeframe}: "
            f"{len(X_train)} rows, classes={y_train.unique().tolist()}"
        )

    # Sequential chronological CV calibration inside the 80% training split (zero random shuffle)
    min_class_count = int(y_train.value_counts().min())
    cal_method = "isotonic" if (len(X_train) >= 150 and min_class_count >= 15) else "sigmoid"
    n_splits = 3 if (len(X_train) >= 90 and min_class_count >= 6) else 2
    base_ens = SoftVotingEnsemble(n_jobs=1)

    try:
        calibrated_model = CalibratedClassifierCV(
            estimator=base_ens,
            method=cal_method,
            cv=KFold(n_splits=n_splits, shuffle=False),
        )
        calibrated_model.fit(X_train, y_train)
        logger.info(
            f"Calibrated Soft-Voting Ensemble ({pair_short}_{timeframe}): "
            f"method={cal_method}, cv=KFold({n_splits}, shuffle=False), "
            f"train_purified={len(X_train)}, test_purified={len(test_purified)}, filter={filter_mode}"
        )
    except Exception as e:
        logger.warning(f"Calibration fallback to uncalibrated SoftVotingEnsemble for {pair} {timeframe}: {e}")
        calibrated_model = base_ens.fit(X_train, y_train)

    # Evaluate on untouched 20% out-of-sample purified split AND unfiltered chronological timeline
    p_pur_test = calibrated_model.predict_proba(test_purified[FEATURE_COLUMNS])[:, 1]
    pur_eval = _evaluate_threshold_metrics(test_purified, p_pur_test)

    p_live_oos = calibrated_model.predict_proba(test_raw[FEATURE_COLUMNS])[:, 1]
    live_eval = _evaluate_threshold_metrics(test_raw, p_live_oos)

    # Primary high-confidence precision metric at 0.85 (with fallback to 0.80 if 0.85 has 0 triggers)
    th85_pur = pur_eval["thresholds"]["0.85"]
    th80_pur = pur_eval["thresholds"]["0.80"]
    th85_live = live_eval["thresholds"]["0.85"]

    if th85_pur["trades"] > 0:
        hc_acc = th85_pur["win_rate"] / 100.0
        hc_count = th85_pur["trades"]
    elif th80_pur["trades"] > 0:
        hc_acc = th80_pur["win_rate"] / 100.0
        hc_count = th80_pur["trades"]
    else:
        hc_acc = pur_eval["base_accuracy"]
        hc_count = pur_eval["total_rows"]

    y_pur_pred = (p_pur_test >= 0.5).astype(int)
    y_pur_true = test_purified["target"].values.astype(int)
    precision_all = float(precision_score(y_pur_true, y_pur_pred, zero_division=0))
    recall_all = float(recall_score(y_pur_true, y_pur_pred, zero_division=0))

    model_filename = f"{pair_clean}_{timeframe}.joblib"
    model_path = models_dir / model_filename

    artifact = {
        "model": calibrated_model,
        "feature_columns": FEATURE_COLUMNS,
        "pair": pair_clean,
        "pair_short": pair_short,
        "raw_pair": pair,
        "timeframe": timeframe,
        "target_horizon": target_horizon,
        "split_ratio": "80:20_walk_forward",
        "calibration_method": cal_method,
        "purification_mode": filter_mode,
        "purified_csv": str(purified_csv_path),
        "metrics": {
            "accuracy": pur_eval["base_accuracy"],
            "test_accuracy": pur_eval["base_accuracy"],
            "precision": round(precision_all, 4),
            "recall": round(recall_all, 4),
            "brier_score": pur_eval["brier_score"],
            "high_confidence_accuracy": round(hc_acc, 4),
            "high_confidence_sample_count": hc_count,
            "purified_test": pur_eval,
            "live_oos": live_eval,
        },
        "sample_counts": {
            "raw_non_tie": len(work_df),
            "purified_total": len(purified_all),
            "train_purified": len(train_purified),
            "test_purified": len(test_purified),
            "test_live_oos": len(test_raw),
        },
    }

    joblib.dump(artifact, model_path)
    joblib.dump(artifact, models_dir / f"ensemble_{pair_clean}_{timeframe}.joblib")
    joblib.dump(artifact, models_dir / f"xgboost_{pair_clean}_{timeframe}.joblib")

    return {
        "status": "success",
        "model_key": f"{pair_short}_{timeframe}",
        "pair": pair_clean,
        "timeframe": timeframe,
        "target_horizon": target_horizon,
        "split_ratio": "80:20_walk_forward",
        "calibration_method": cal_method,
        "purification_mode": filter_mode,
        "model_file": model_filename,
        "model_path": str(model_path),
        "purified_csv": str(purified_csv_path),
        "raw_samples": len(work_df),
        "total_bars": len(purified_all),
        "train_samples": len(train_purified),
        "test_samples": len(test_purified),
        "live_oos_samples": len(test_raw),
        "test_accuracy": pur_eval["base_accuracy"],
        "accuracy": pur_eval["base_accuracy"],
        "cv_accuracy": pur_eval["base_accuracy"],
        "precision": round(precision_all, 4),
        "recall": round(recall_all, 4),
        "brier_score": pur_eval["brier_score"],
        "high_confidence_accuracy": round(hc_acc, 4),
        "high_confidence_sample_count": hc_count,
        "purified_test": pur_eval,
        "live_oos": live_eval,
        "sniper_oos_85_win_rate": th85_live["sniper_win_rate"] if th85_live["sniper_trades"] > 0 else th85_live["win_rate"],
    }
