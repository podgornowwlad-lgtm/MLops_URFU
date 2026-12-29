"""Проверка выгрузки для кампании удержания без изменения рабочей модели."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from bank_churn.artifacts import load_bundle
from bank_churn.config import ExperimentConfig, Settings
from bank_churn.data import load_dataset, split_dataset
from bank_churn.evaluation import compute_metrics
from bank_churn.inference import ChurnPredictor

WATCH = ["NumOfProducts", "Age", "IsActiveMember", "Geography", "Exited"]
PSI_LIMIT = 0.2


def make_windows(test: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    """Эталон не пересекается с кампанией. Сценарии ошибки сравниваем попарно."""
    ref, base = train_test_split(test, test_size=0.5, random_state=seed, stratify=test.Exited)
    # Меняем состав кампании. Истинные метки клиентов сохраняем.
    removed = base.loc[base.Exited == 0].sample(frac=0.25, random_state=seed)
    correct = base.drop(removed.index)
    # Ошибка агрегации: один продукт учитывают дважды у части клиентов.
    order = correct.loc[correct.NumOfProducts == 1].sample(frac=1, random_state=seed + 1)
    warning = correct.copy()
    warning.loc[order.index[: round(len(order) * 0.65)], "NumOfProducts"] = 2
    affected = order.iloc[: round(len(order) * 0.95)]
    incident = correct.copy()
    incident.loc[affected.index, "NumOfProducts"] = 2
    return {
        "reference": ref,
        "baseline": base,
        "warning": warning,
        "incident": incident,
        "repaired": correct,
        "age_probe": base.assign(Age=base.Age + 5),
    }


def audit_groups(scored: pd.DataFrame) -> dict[str, Any]:
    """Охват, пропуски и ложные тревоги с явными знаменателями для двух групп."""
    if set(scored.Gender) != {"Female", "Male"}:
        raise ValueError("Expected both Female and Male in Gender")
    groups = {}
    for gender, rows in scored.groupby("Gender", observed=True):
        tn, fp, fn, tp = confusion_matrix(rows.Exited, rows.flag, labels=[0, 1]).ravel().tolist()
        if not (tp + fn and tn + fp):
            raise ValueError(f"Cannot estimate TPR and FPR for {gender}: missing class")
        groups[str(gender)] = {
            "n": len(rows),
            "exited": tp + fn,
            "missed": fn,
            "selection": (tp + fp) / len(rows),
            "tpr": tp / (tp + fn),
            "fpr": fp / (tn + fp),
            "f1": 2 * tp / (2 * tp + fp + fn),
        }
    gaps = {k: abs(groups["Female"][k] - groups["Male"][k]) for k in ("tpr", "fpr", "selection")}
    return {"groups": groups, "gaps": gaps, "equalized_odds_gap": max(gaps["tpr"], gaps["fpr"])}


def evaluate_batch(predictor: ChurnPredictor, batch: pd.DataFrame) -> dict[str, Any]:
    """Метки нужны только для оценки, идентификаторы клиентов в отчёт не выводятся."""
    pred = predictor.predict(batch.drop(columns="Exited"))
    scored = batch.assign(flag=pred.churn_flag.to_numpy())
    metrics = compute_metrics(scored.Exited, pred.churn_probability.to_numpy(), predictor.threshold)
    return {
        "size": len(scored),
        "churn_rate": float(scored.Exited.mean()),
        "two_products": float((scored.NumOfProducts == 2).mean()),
        "contacts": int(scored.flag.sum()),
        "missed": int(((scored.Exited == 1) & (scored.flag == 0)).sum()),
        **metrics,
        **audit_groups(scored),
    }


def drift_report(ref: pd.DataFrame, batch: pd.DataFrame, destination: Path) -> dict[str, Any]:
    """PSI по четырём полям из ДЗ №3, отдельный тест долей для целевого класса."""
    os.environ.setdefault("EVIDENTLY_DISABLE_TELEMETRY", "1")
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    schema = DataDefinition(
        numerical_columns=["Age"],
        categorical_columns=["NumOfProducts", "IsActiveMember", "Geography", "Exited"],
    )
    preset = DataDriftPreset(
        method="psi",
        threshold=PSI_LIMIT,
        per_column_method={"Exited": "z"},
        per_column_threshold={"Exited": 0.01},
    )
    snapshot = Report([preset], include_tests=True).run(
        current_data=Dataset.from_pandas(batch[WATCH], data_definition=schema),
        reference_data=Dataset.from_pandas(ref[WATCH], data_definition=schema),
    )
    snapshot.save_html(str(destination))
    results = snapshot.dict()
    decisions = {test["metric_config"]["metric_id"]: test["status"] for test in results["tests"]}
    return {
        m["config"]["column"]: {
            "method": m["config"]["method"],
            "value": float(m["value"]),
            "limit": m["config"]["threshold"],
            "detected": decisions[m["id"]] == "FAIL",
        }
        for m in results["metrics"]
        if "column" in m["config"]
    }


def run_monitoring(settings: Settings, cfg: ExperimentConfig) -> dict[str, Any]:
    """Восстановить hold-out и проверить, что оценка совпадает с паспортом."""
    frame = load_dataset(settings.data_path, cfg.columns)
    if frame[[*WATCH, "Gender"]].isna().any().any():
        raise ValueError("Missing values in monitored fields")
    split = split_dataset(frame, cfg.columns, cfg.validation)
    bundle = load_bundle(settings.model_path)
    predictor = ChurnPredictor(bundle)
    test = split.x_test.assign(Exited=split.y_test)
    score = evaluate_batch(predictor, test)
    expected = bundle.metadata["test_metrics"]
    if len(test) != bundle.metadata["n_test"] or not all(
        math.isclose(score[k], expected[k], abs_tol=1e-8) for k in ("f1", "roc_auc")
    ):
        raise ValueError("Test metrics do not match the model. Check train.csv and split_seed.")
    windows = make_windows(test, cfg.seed)
    ref = windows.pop("reference")
    out = settings.reports_dir / "monitoring"
    out.mkdir(parents=True, exist_ok=True)
    stages = {}
    for name, batch in windows.items():
        stages[name] = {
            **evaluate_batch(predictor, batch),
            "drift": drift_report(ref, batch, out / f"{name}.html"),
        }
    changed = windows["incident"].NumOfProducts.ne(windows["repaired"].NumOfProducts)
    report = {
        "training": {
            key: bundle.metadata[key]
            for key in ("n_train", "n_test", "n_trials", "best_params", "cv_score", "test_metrics")
        },
        "decision_threshold": predictor.threshold,
        "reference_n": len(ref),
        "changed_products": int(changed.sum()),
        "stages": stages,
    }
    (out / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    exporter = BatchExporter()
    for stage in ("warning", "incident", "repaired"):
        exporter.publish(stages[stage])
        exporter.save(out / f"{stage}.prom")
    return report


class BatchExporter:
    """Одни и те же временные ряды обновляются при смене выгрузки."""

    def __init__(self) -> None:
        from prometheus_client import CollectorRegistry, Gauge

        self.registry = CollectorRegistry()
        self.metrics = {
            name: Gauge(f"bank_churn_{name}", description, registry=self.registry)
            for name, description in {
                "f1": "F1 on the last labelled batch",
                "recall": "Share of actual churners selected",
                "product_psi": "PSI for NumOfProducts versus reference",
                "missed": "False negatives in the last labelled batch",
            }.items()
        }

    def publish(self, batch: dict[str, Any]) -> None:
        for key in ("f1", "recall", "missed"):
            self.metrics[key].set(batch[key])
        self.metrics["product_psi"].set(batch["drift"]["NumOfProducts"]["value"])

    def save(self, path: Path) -> None:
        from prometheus_client import write_to_textfile

        write_to_textfile(str(path), self.registry)

    def serve(self, stages: dict[str, Any], restore_after: int) -> None:
        from threading import Event

        from prometheus_client import start_http_server

        self.publish(stages["incident"])
        server, thread = start_http_server(9214, addr="127.0.0.1", registry=self.registry)
        print("incident → http://127.0.0.1:9214/metrics", flush=True)
        try:
            if restore_after:
                Event().wait(restore_after)
                self.publish(stages["repaired"])
                print("repaired → http://127.0.0.1:9214/metrics", flush=True)
            Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
