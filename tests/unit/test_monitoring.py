import json

import pandas as pd
import pytest

from bank_churn.config import ExperimentConfig, Settings
from bank_churn.monitoring import audit_groups, make_windows, run_monitoring
from bank_churn.workflows import run_training


def test_pairs(churn_df: pd.DataFrame) -> None:
    windows = make_windows(churn_df, 42)
    repaired = windows["repaired"]
    assert windows["reference"].index.intersection(windows["baseline"].index).empty
    assert windows["age_probe"].Age.equals(windows["baseline"].Age + 5)
    assert repaired.Exited.mean() > windows["baseline"].Exited.mean()
    previous: set[int] = set()
    for stage in ("warning", "incident"):
        batch = windows[stage]
        pd.testing.assert_frame_equal(
            batch.drop(columns="NumOfProducts"), repaired.drop(columns="NumOfProducts")
        )
        changed = batch.NumOfProducts.ne(repaired.NumOfProducts)
        assert previous < set(batch.index[changed])
        assert repaired.loc[changed, "NumOfProducts"].eq(1).all()
        assert batch.loc[changed, "NumOfProducts"].eq(2).all()
        previous = set(batch.index[changed])


def test_group_rates() -> None:
    df = pd.DataFrame(
        {
            "Gender": ["Female"] * 4 + ["Male"] * 4,
            "Exited": [0, 0, 1, 1] * 2,
            "flag": [0, 1, 1, 1, 0, 0, 1, 0],
        }
    )
    result = audit_groups(df)
    assert result["groups"]["Female"]["tpr"] == 1
    assert result["groups"]["Male"]["fpr"] == 0
    assert result["equalized_odds_gap"] == 0.5
    with pytest.raises(ValueError, match="missing class"):
        audit_groups(df.iloc[:6])
    with pytest.raises(ValueError, match="Gender"):
        audit_groups(df.iloc[:4])


@pytest.mark.integration
def test_report(settings: Settings, experiment: ExperimentConfig) -> None:
    pytest.importorskip("evidently")
    pytest.importorskip("prometheus_client")
    run_training(settings, experiment)
    result = run_monitoring(settings, experiment)
    out = settings.reports_dir / "monitoring"
    assert result == json.loads((out / "audit.json").read_text())
    assert result["changed_products"] > 0
    for stage, row in result["stages"].items():
        assert (out / f"{stage}.html").stat().st_size > 0
        assert row["drift"]["NumOfProducts"]["method"] == "psi"
        assert row["drift"]["Exited"]["method"] == "z"
        if stage in {"incident", "repaired", "warning"}:
            assert f"bank_churn_f1 {row['f1']}" in (out / f"{stage}.prom").read_text()
