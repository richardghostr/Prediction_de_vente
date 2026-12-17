from types import SimpleNamespace


def test_demo_without_reference_data_returns_an_empty_state(tmp_path):
    from src.serve.service import Ctx, _summary_compute

    data = SimpleNamespace(
        known_future=[],
        stock_col=None,
        excluded_keys=lambda: [],
        unreliable_periods=[],
        source_path=lambda split: tmp_path / f"{split}.csv",
    )
    ctx = Ctx("demo", "Démo — données de référence", "demo", SimpleNamespace(data=data), None)

    summary = _summary_compute(ctx)

    assert summary["has_data"] is False
    assert summary["n_series"] == 0
    assert summary["run"] is None
    assert summary["data_start"] is None
    assert summary["data_end"] is None
