from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from volarb.config import build_config
from volarb.rv.report import (
    export_candidates_csv,
    export_candidates_json,
    export_diagnostics_json,
    export_trade_ideas_csv,
    export_trade_ideas_json,
    summarize_scan,
)
from volarb.rv.scanner import SurfaceRVScanner


def _project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


DEFAULT_OUTPUT_DIR = _project_root() / "outputs"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan an option chain for surface-relative RV candidates."
    )
    parser.add_argument("ticker", help="Ticker symbol, e.g. AAPL")
    parser.add_argument(
        "--mode",
        choices=["balanced", "conservative", "exploratory"],
        default="balanced",
    )
    parser.add_argument("--dte-min", type=int)
    parser.add_argument("--dte-max", type=int)
    parser.add_argument("--min-oi", type=int, dest="min_open_interest")
    parser.add_argument("--min-volume", type=int)
    parser.add_argument("--max-spread", type=float, dest="max_proportional_spread")
    parser.add_argument("--min-z", type=float, dest="min_abs_residual_z")
    parser.add_argument("--min-net-edge", type=float)
    parser.add_argument(
        "--include-itm-candidates",
        action="store_true",
        help="Allow ITM contracts to become candidates instead of using OTM-only signals.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--json",
        action="store_true",
        dest="export_json",
        help="Also export JSON files.",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        default=True,
        dest="export_csv",
        help="Export CSV files. Enabled by default.",
    )
    parser.add_argument(
        "--no-csv",
        action="store_false",
        dest="export_csv",
        help="Disable default CSV exports.",
    )
    parser.add_argument("--top", type=int, default=15)
    return parser


def _config_from_args(args: argparse.Namespace):
    overrides = {
        "dte_min": args.dte_min,
        "dte_max": args.dte_max,
        "min_open_interest": args.min_open_interest,
        "min_volume": args.min_volume,
        "max_proportional_spread": args.max_proportional_spread,
        "min_abs_residual_z": args.min_abs_residual_z,
        "min_net_edge": args.min_net_edge,
        "use_otm_only_for_candidates": False if args.include_itm_candidates else None,
    }
    return build_config(args.mode, **overrides)


def _print_summary(console: Console, result) -> None:
    diagnostics = result.diagnostics_summary
    summary_table = Table(title="Scan Summary", show_header=False)
    summary_table.add_column("Metric")
    summary_table.add_column("Value")
    summary_table.add_row("Ticker", result.ticker)
    summary_table.add_row(
        "Spot", f"{result.spot:.2f}" if result.spot is not None else "n/a"
    )
    summary_table.add_row("Quote Date", str(result.quote_date or "n/a"))
    summary_table.add_row("Rows Loaded", str(diagnostics.get("rows_loaded", 0)))
    summary_table.add_row(
        "Surface Rows", str(diagnostics.get("rows_surface_eligible", 0))
    )
    summary_table.add_row("Candidates", str(diagnostics.get("candidates_count", 0)))
    summary_table.add_row("Trade Ideas", str(diagnostics.get("trade_ideas_count", 0)))
    summary_table.add_row(
        "Surface Fit",
        "OK" if diagnostics.get("surface_fit_success") else "Fallback/Warning",
    )
    console.print(summary_table)


def _contract_label(row: pd.Series) -> str:
    expiration = (
        pd.Timestamp(row["expiration"]).date()
        if pd.notna(row.get("expiration"))
        else "n/a"
    )
    return f"{row.get('contract_symbol', '')} ({expiration} {row.get('strike', float('nan')):.2f})"


def _print_candidates(console: Console, candidates: pd.DataFrame, top_n: int) -> None:
    if candidates.empty:
        console.print(
            Panel(
                "No candidate contracts passed the configured thresholds.",
                title="Candidates",
            )
        )
        return

    table = Table(title=f"Top Candidate Contracts ({min(top_n, len(candidates))})")
    for column in [
        "rank",
        "contract",
        "expiration",
        "dte",
        "type",
        "strike",
        "bid",
        "ask",
        "mid",
        "market_iv",
        "fair_iv",
        "iv_residual",
        "residual_z",
        "dollar_edge",
        "net_edge",
        "spread_pct",
        "open_interest",
        "volume",
        "score",
        "direction",
    ]:
        table.add_column(column)

    for rank, (_, row) in enumerate(candidates.head(top_n).iterrows(), start=1):
        table.add_row(
            str(rank),
            _contract_label(row),
            str(pd.Timestamp(row["expiration"]).date()),
            str(int(row["dte"])),
            str(row["option_type"]),
            f"{row['strike']:.2f}",
            f"{row['bid']:.2f}",
            f"{row['ask']:.2f}",
            f"{row['mid']:.2f}",
            f"{row['market_iv']:.4f}",
            f"{row['fair_iv']:.4f}",
            f"{row['iv_residual']:.4f}",
            f"{row['residual_z']:.2f}",
            f"{row['dollar_edge']:.4f}",
            f"{row['net_edge']:.4f}",
            f"{100 * row['proportional_spread']:.2f}%",
            str(int(row["open_interest"])),
            str(int(row["volume"])),
            f"{row['signal_score']:.4f}",
            str(row["richness_direction"]),
        )
    console.print(table)


def _legs_short_text(legs_json: str) -> str:
    legs = json.loads(legs_json)
    parts = [
        f"{leg['action'][0].upper()}{leg['option_type'][0].upper()} {leg['strike']:.0f}"
        for leg in legs
    ]
    return " / ".join(parts)


def _print_trades(console: Console, trades: pd.DataFrame, top_n: int) -> None:
    if trades.empty:
        console.print(
            Panel(
                "No bounded-risk verticals were produced from the current candidates.",
                title="Trade Ideas",
            )
        )
        return

    table = Table(title=f"Top Trade Ideas ({min(top_n, len(trades))})")
    for column in [
        "rank",
        "strategy",
        "expiration",
        "legs",
        "entry_mid",
        "max_profit",
        "max_loss",
        "net_edge",
        "confidence",
        "rationale_short",
    ]:
        table.add_column(column)

    for rank, (_, row) in enumerate(trades.head(top_n).iterrows(), start=1):
        table.add_row(
            str(rank),
            str(row["strategy_type"]),
            str(pd.Timestamp(row["expiration"]).date()),
            _legs_short_text(row["legs"]),
            f"{row['entry_mid']:.4f}",
            f"{row['max_profit']:.4f}",
            f"{row['max_loss']:.4f}",
            f"{row['net_edge']:.4f}",
            str(row["confidence_bucket"]),
            str(row["rationale_short"]),
        )
    console.print(table)


def _print_diagnostics(console: Console, result) -> None:
    diagnostics = result.diagnostics_summary
    diag_table = Table(title="Diagnostics", show_header=False)
    diag_table.add_column("Key")
    diag_table.add_column("Value")
    for key in [
        "rows_loaded",
        "rows_valid_bid_ask",
        "rows_surface_eligible",
        "rows_liquidity_pass",
        "candidates_count",
        "trade_ideas_count",
        "median_spread",
        "median_iv",
        "surface_fit_success",
    ]:
        value = diagnostics.get(key)
        if isinstance(value, float):
            display = f"{value:.4f}" if pd.notna(value) else "n/a"
        else:
            display = str(value)
        diag_table.add_row(key, display)
    console.print(diag_table)

    warnings = diagnostics.get("warnings", []) or []
    if warnings:
        console.print(
            Panel("\n".join(f"- {warning}" for warning in warnings), title="Warnings")
        )


def _export_results(
    result, output_dir: str, export_csv: bool, export_json: bool
) -> list[Path]:
    if not export_csv and not export_json:
        return []
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = pd.Timestamp.now(tz="UTC").tz_localize(None).strftime("%Y%m%d_%H%M%S")
    base_name = f"{result.ticker}_{timestamp}"
    paths: list[Path] = []

    if export_csv:
        paths.append(
            export_candidates_csv(result, output_root / f"{base_name}_candidates.csv")
        )
        paths.append(
            export_trade_ideas_csv(result, output_root / f"{base_name}_trades.csv")
        )
    if export_json:
        paths.append(
            export_candidates_json(result, output_root / f"{base_name}_candidates.json")
        )
        paths.append(
            export_trade_ideas_json(result, output_root / f"{base_name}_trades.json")
        )
        paths.append(
            export_diagnostics_json(
                result, output_root / f"{base_name}_diagnostics.json"
            )
        )

    return paths


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    console = Console()
    config = _config_from_args(args)
    scanner = SurfaceRVScanner(config)

    console.print(
        Panel(
            "Research tool only - surfaces candidates, not guaranteed arbitrage or financial advice.",
            title="VolArb Surface RV Scanner",
        )
    )
    result = scanner.scan(args.ticker)
    console.print(summarize_scan(result))

    if result.error:
        console.print(Panel(result.error, title="Scan Error", style="red"))
        _print_diagnostics(console, result)
        return 1

    _print_summary(console, result)
    _print_candidates(console, result.candidates, args.top)
    _print_trades(console, result.trade_ideas, args.top)
    _print_diagnostics(console, result)

    exported_paths = _export_results(
        result, args.output_dir, args.export_csv, args.export_json
    )
    if exported_paths:
        console.print(
            Panel(
                "\n".join(str(path) for path in exported_paths), title="Exported Files"
            )
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
