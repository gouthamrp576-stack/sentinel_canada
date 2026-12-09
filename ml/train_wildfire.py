"""Train and evaluate the wildfire escape model (will a new fire grow past 200 ha?).

    python -m ml.train_wildfire                 # full data, 50 Optuna trials
    python -m ml.train_wildfire --sample --trials 5   # quick run on the committed sample (CI)

Evaluation design (graded must-have):
- Split by TIME: train 2000-2018, validate 2019-2021, test 2022-2024 (test = "the future").
- Baselines: (1) rule "FWI > X", (2) logistic regression. XGBoost must beat both.
- Tuning (Optuna) and threshold choice use VALIDATION only. Test is touched once at the end.
- Metric: recall first (a missed escape is the worst error), precision kept as high as possible.
  Threshold = highest precision on validation with recall >= 0.80.
- Error analysis: confusion matrix + where the missed escapes are.
- Explainability: TreeSHAP global importance + 3 single predictions in plain words.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_LABELS, FIRE_FEATURES, reason_text

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "ml" / "data" / "wildfire_dataset.csv"
SAMPLE = ROOT / "data" / "sample" / "wildfire_sample.csv"
MODELS = ROOT / "ml" / "models"
REPORTS = ROOT / "ml" / "reports"
TARGET_RECALL = 0.80
UNCERTAIN_RECALL = 0.95


# ---------------- pure helpers (unit-tested) ----------------
def time_split(df: pd.DataFrame, sample_mode: bool = False):
    if sample_mode:  # the small sample has few rows per year: use a 60/20/20 time-ordered split
        df = df.sort_values("date")
        n = len(df)
        return df.iloc[: int(n * 0.6)], df.iloc[int(n * 0.6): int(n * 0.8)], df.iloc[int(n * 0.8):]
    return df[df.year <= 2018], df[df.year.between(2019, 2021)], df[df.year >= 2022]


def pick_threshold(y_true, scores, min_recall: float = TARGET_RECALL) -> float:
    """Highest-precision threshold whose recall is still >= min_recall."""
    p, r, t = precision_recall_curve(y_true, scores)
    p, r = p[:-1], r[:-1]  # last point has no threshold
    ok = r >= min_recall
    if not ok.any():
        return float(t.min())
    best = np.argmax(np.where(ok, p, -1))
    return float(t[best])


def metrics_at(y_true, scores, thr: float) -> dict:
    pred = (np.asarray(scores) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "recall": round(recall_score(y_true, pred, zero_division=0), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, pred, zero_division=0), 4),
        "pr_auc": round(average_precision_score(y_true, scores), 4),
        "roc_auc": round(roc_auc_score(y_true, scores), 4) if len(set(y_true)) > 1 else None,
        "flagged_share": round(pred.mean(), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(pred)),
        "positives": int(np.sum(y_true)),
    }


# ---------------- training ----------------
def tune_xgb(Xtr, ytr, Xva, yva, trials: int, seed: int = 42) -> dict:
    import optuna
    from xgboost import XGBClassifier

    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))  # class weight for ~3 % positives

    def objective(trial):
        # Search space favours simpler, regularised trees (v1 overfit: train PR-AUC 0.69 vs val 0.34)
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 0.9),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
            "min_child_weight": trial.suggest_float("min_child_weight", 5, 100, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1, 50, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 10, log=True),
            "gamma": trial.suggest_float("gamma", 0, 5),
        }
        m = XGBClassifier(**params, scale_pos_weight=spw, eval_metric="aucpr", tree_method="hist",
                          random_state=seed, n_jobs=-1)
        m.fit(Xtr, ytr)
        return average_precision_score(yva, m.predict_proba(Xva)[:, 1])  # validation PR-AUC

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials, show_progress_bar=True)
    print(f"Best validation PR-AUC {study.best_value:.4f} with {study.best_params}")
    return {**study.best_params, "scale_pos_weight": spw}


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    import xgboost as xgb

    return model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]


def explain_row(model, X: pd.DataFrame, i: int, k: int = 3) -> list[dict]:
    sv = shap_values(model, X.iloc[[i]])[0]
    order = np.argsort(-np.abs(sv))[:k]
    return [
        {
            "feature": FEATURE_LABELS[X.columns[j]],
            "value": None if pd.isna(X.iloc[i, j]) else round(float(X.iloc[i, j]), 2),
            "impact": round(float(sv[j]), 3),
            "text": reason_text(X.columns[j], float(X.iloc[i, j]), float(sv[j])),
        }
        for j in order
    ]


def error_analysis(test: pd.DataFrame, proba: np.ndarray, thr: float) -> dict:
    t = test.copy()
    t["proba"], t["pred"] = proba, (proba >= thr).astype(int)
    pos = t[t.escaped == 1]
    missed = pos[pos.pred == 0]

    def recall_by(col):
        g = pos.groupby(col)["pred"].agg(["count", "mean"]).rename(columns={"mean": "recall"})
        return g[g["count"] >= 5].round(3).reset_index().to_dict(orient="records")

    pos_bins = pd.cut(pos["dist_community_km"], [0, 25, 75, 150, 5000], labels=["<25", "25-75", "75-150", ">150"])
    pos = pos.assign(dist_band=pos_bins.astype(str))
    return {
        "missed_escapes": int(len(missed)),
        "caught_escapes": int(len(pos) - len(missed)),
        "recall_by_cause": recall_by("cause"),
        "recall_by_agency": recall_by("src_agency"),
        "recall_by_month": recall_by("month"),
        "recall_by_distance_km": recall_by("dist_band"),
        "missed_examples": missed.sort_values("size_ha", ascending=False).head(10)[
            ["nfdbfireid", "src_agency", "date", "cause", "fwi", "wind", "rh", "size_ha", "proba"]
        ].astype(str).to_dict(orient="records"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--trials", type=int, default=50)
    args = ap.parse_args()

    from xgboost import XGBClassifier

    path = SAMPLE if args.sample else FULL
    df = pd.read_csv(path, parse_dates=["date"])
    df["month"] = df["date"].dt.month
    train, val, test = time_split(df, sample_mode=args.sample)
    print(f"Rows: train {len(train):,} | val {len(val):,} | test {len(test):,}; "
          f"escape rate train {train.escaped.mean():.2%} test {test.escaped.mean():.2%}")
    Xtr, ytr = train[FIRE_FEATURES], train.escaped.values
    Xva, yva = val[FIRE_FEATURES], val.escaped.values
    Xte, yte = test[FIRE_FEATURES], test.escaped.values

    results: dict = {}
    # --- Baseline 1: FWI rule ---
    fwi_thr = pick_threshold(yva, val.fwi.values)
    results["baseline_fwi_rule"] = {"rule": f"FWI >= {fwi_thr:.1f}",
                                    "val": metrics_at(yva, val.fwi.values, fwi_thr),
                                    "test": metrics_at(yte, test.fwi.values, fwi_thr)}
    # --- Baseline 2: logistic regression ---
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(class_weight="balanced", max_iter=2000))
    lr.fit(Xtr, ytr)
    lr_thr = pick_threshold(yva, lr.predict_proba(Xva)[:, 1])
    results["baseline_logreg"] = {"val": metrics_at(yva, lr.predict_proba(Xva)[:, 1], lr_thr),
                                  "test": metrics_at(yte, lr.predict_proba(Xte)[:, 1], lr_thr)}

    # --- XGBoost tuned on validation ---
    params = tune_xgb(Xtr, ytr, Xva, yva, args.trials)
    model = XGBClassifier(**params, eval_metric="aucpr", tree_method="hist", random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)
    p_tr, p_va, p_te = (model.predict_proba(X)[:, 1] for X in (Xtr, Xva, Xte))
    thr = pick_threshold(yva, p_va, TARGET_RECALL)
    uncertain_from = min(pick_threshold(yva, p_va, UNCERTAIN_RECALL), thr * 0.999)
    results["xgboost"] = {"train": metrics_at(ytr, p_tr, thr), "val": metrics_at(yva, p_va, thr),
                          "test": metrics_at(yte, p_te, thr), "params": params}

    prec = results["xgboost"]["test"]["precision"]
    crew = (f"Out of 100 fires flagged, about {round(prec * 100)} truly grow past 200 ha; "
            f"the model catches {results['xgboost']['test']['recall']:.0%} of escaping fires on 2022-2024 data.")
    print("\n" + crew)

    # --- Explainability ---
    sv = shap_values(model, Xte)
    importance = sorted(
        ({"feature": FEATURE_LABELS[f], "mean_abs_shap": round(float(np.abs(sv[:, i]).mean()), 4)}
         for i, f in enumerate(FIRE_FEATURES)), key=lambda d: -d["mean_abs_shap"])
    te = test.reset_index(drop=True)
    picks = {
        "true_positive": np.where((yte == 1) & (p_te >= thr))[0],
        "false_negative": np.where((yte == 1) & (p_te < thr))[0],
        "true_negative": np.where((yte == 0) & (p_te < uncertain_from))[0],
    }
    examples = []
    for kind, idx in picks.items():
        if len(idx):
            i = int(idx[np.argmax(p_te[idx])]) if kind != "true_negative" else int(idx[0])
            examples.append({
                "kind": kind, "fire_id": str(te.loc[i, "nfdbfireid"]), "date": str(te.loc[i, "date"].date()),
                "agency": str(te.loc[i, "src_agency"]), "final_size_ha": float(te.loc[i, "size_ha"]),
                "probability": round(float(p_te[i]), 3), "reasons": explain_row(model, Xte.reset_index(drop=True), i),
            })
    errors = error_analysis(te.assign(month=te["date"].dt.month), p_te, thr)

    # PR curve points for the UI (validation)
    p, r, t = precision_recall_curve(yva, p_va)
    step = max(len(t) // 60, 1)
    pr_curve = [{"recall": round(float(r[i]), 3), "precision": round(float(p[i]), 3), "threshold": round(float(t[i]), 3)}
                for i in range(0, len(t), step)]

    version = "wildfire-xgb-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    report = {
        "version": version, "data": str(path.name), "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "threshold": round(thr, 4), "uncertain_from": round(uncertain_from, 4),
        "threshold_rule": f"highest validation precision with recall >= {TARGET_RECALL}",
        "crew_terms": crew, "results": results, "feature_importance": importance,
        "examples": examples, "error_analysis": errors, "pr_curve_val": pr_curve,
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FIRE_FEATURES, "threshold": thr, "uncertain_from": uncertain_from,
                 "version": version, "metrics": results["xgboost"]["test"]}, MODELS / "wildfire_model.joblib")
    (MODELS / "wildfire_metrics.json").write_text(json.dumps(report, indent=2, default=str))
    _plots(model, Xte, sv, yte, p_te, thr)
    _mlflow(params, results, version)

    print("\n=== Results (test 2022-2024) ===")
    for name in ["baseline_fwi_rule", "baseline_logreg", "xgboost"]:
        m = results[name]["test"]
        print(f"{name:18s} recall {m['recall']:.3f} precision {m['precision']:.3f} F1 {m['f1']:.3f} PR-AUC {m['pr_auc']:.3f}")
    x = results["xgboost"]
    print(f"Overfit check PR-AUC: train {x['train']['pr_auc']} | val {x['val']['pr_auc']} | test {x['test']['pr_auc']}")
    print(f"Saved model {version} -> {MODELS / 'wildfire_model.joblib'}")


def _plots(model, Xte, sv, yte, p_te, thr) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay

        ConfusionMatrixDisplay(confusion_matrix(yte, (p_te >= thr).astype(int)),
                               display_labels=["contained", "escaped"]).plot(cmap="Oranges")
        plt.title("Wildfire escape - test 2022-2024")
        plt.savefig(REPORTS / "confusion_matrix.png", dpi=130, bbox_inches="tight")
        plt.close()
        import shap

        shap.summary_plot(sv, Xte.rename(columns=FEATURE_LABELS), show=False, max_display=12)
        plt.savefig(REPORTS / "shap_summary.png", dpi=130, bbox_inches="tight")
        plt.close()
    except Exception as e:  # plots are nice-to-have; never fail training for them
        print(f"(plots skipped: {e})")


def _mlflow(params, results, version) -> None:
    try:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        mlflow.set_experiment("sentinel-wildfire")
        with mlflow.start_run(run_name=version):
            mlflow.log_params({k: round(v, 5) if isinstance(v, float) else v for k, v in params.items()})
            for split in ["train", "val", "test"]:
                for k in ["recall", "precision", "f1", "pr_auc"]:
                    mlflow.log_metric(f"{split}_{k}", results["xgboost"][split][k])
            mlflow.log_artifact(str(MODELS / "wildfire_metrics.json"))
        print("Logged run to MLflow (mlflow ui --backend-store-uri sqlite:///mlflow.db)")
    except Exception as e:
        print(f"(MLflow logging skipped: {e})")


if __name__ == "__main__":
    main()
