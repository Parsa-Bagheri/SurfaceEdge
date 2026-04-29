from pathlib import Path

import pandas as pd

from volarb.cli.main import DEFAULT_OUTPUT_DIR, _export_results, build_parser
from volarb.config import build_config
from volarb.data.schemas import ScanResult


def test_cli_exports_csv_by_default():
    args = build_parser().parse_args(["AAPL"])
    assert args.export_csv is True
    assert args.export_json is False


def test_default_output_dir_is_project_root_absolute():
    args = build_parser().parse_args(["AAPL"])
    expected_output_dir = Path(__file__).resolve().parents[1] / "outputs"

    assert Path(args.output_dir).is_absolute()
    assert Path(args.output_dir) == DEFAULT_OUTPUT_DIR
    assert Path(args.output_dir) == expected_output_dir


def test_cli_can_disable_default_csv_export():
    args = build_parser().parse_args(["AAPL", "--no-csv"])
    assert args.export_csv is False


def test_default_export_writes_csv_files_only(tmp_path: Path):
    result = ScanResult(
        ticker="TEST",
        spot=100.0,
        quote_date="2025-01-02T00:00:00",
        config=build_config("balanced"),
        candidates=pd.DataFrame([{"contract_symbol": "TESTC100", "net_edge": 0.1}]),
        trade_ideas=pd.DataFrame(
            [{"strategy_type": "long_call_vertical", "net_edge": 0.1}]
        ),
        diagnostics_summary={"rows_loaded": 1},
    )

    paths = _export_results(result, tmp_path, export_csv=True, export_json=False)
    path_names = sorted(path.name for path in paths)

    assert len(path_names) == 2
    assert any(name.endswith("_candidates.csv") for name in path_names)
    assert any(name.endswith("_trades.csv") for name in path_names)
    assert not any(name.endswith(".json") for name in path_names)
