# VolArb Surface RV Scanner

VolArb Surface RV Scanner is a lightweight options relative-value research tool that looks for contracts whose market implied volatility appears locally rich or cheap versus a fitted fair implied-volatility surface. It does not claim guaranteed arbitrage. Instead, it surfaces research candidates, estimates whether the signal survives spread costs, and proposes simple bounded-risk vertical spreads when appropriate.

## IV calculation process

The scanner recomputes `market_iv` from the bid/ask mid instead of relying on vendor IV. For each cleaned quote, it solves for the volatility that makes Black-Scholes-Merton match the mid price, using the contract strike, time to expiry, configured risk-free rate, dividend yield, and option type. Quotes outside model price bounds, or quotes that cannot imply a finite IV, are rejected before surface fitting.

The fair value process is surface-relative:

- infer the per-expiry forward, preferably from put-call parity
- convert strikes to forward log-moneyness
- fit a fair IV surface, preferably using OTM quotes and total implied variance
- predict `fair_iv` for each contract
- price each contract with BSM using `fair_iv`
- compare `market_iv - fair_iv` and `market_mid - fair_price`

The repricing step is not circular because `fair_price` is not computed from the contract's own `market_iv`. `market_iv` is the observed input; `fair_iv` is predicted from the fitted neighboring surface and is used for the fair-price comparison.

Candidate signals are OTM-only by default. This keeps the scanner on the cleaner side of the listed market and avoids treating ITM American-option carry and early-exercise effects as volatility relative value. Use `--include-itm-candidates` for exploratory scans that intentionally include ITM contracts.

## Formulas

- `F = K + exp(rT)(C_mid - P_mid)` when a same-strike call/put pair is usable
- fallback `F = S exp((r - q)T)`
- `k = log(K / F)`
- `w = sigma^2 T`
- `iv_residual = market_iv - fair_iv`
- `dollar_edge = market_mid - fair_price`
- `net_edge = abs(dollar_edge) - half_spread`

## Modes

- `balanced`: default research mode with moderate liquidity and edge thresholds
- `conservative`: tighter DTE, tighter spread tolerance, higher OI and stronger z-score requirements
- `exploratory`: wider DTE window and looser liquidity thresholds for idea generation

## Installation

```bash
cd volarb-surface-rv-scanner
pip install -e .
```

For tests:

```bash
pip install -e .[dev]
pytest
```

## CLI usage

Run via module:

```bash
python -m volarb.cli.main AAPL
```

Or use the console script:

```bash
volarb-scan AAPL
volarb-scan SPY --mode conservative
volarb-scan TSLA --mode exploratory --top 30 --json
```

CSV export is enabled by default for CLI runs. Use `--no-csv` if you only want terminal output, and use `--json` when JSON exports are also needed.
By default, exports are written to the project-root `outputs/` directory, regardless of the directory where the command is run.

Supported options include:

- `--mode balanced|conservative|exploratory`
- `--dte-min`
- `--dte-max`
- `--min-oi`
- `--min-volume`
- `--max-spread`
- `--min-z`
- `--min-net-edge`
- `--include-itm-candidates`
- `--output-dir`
- `--csv` enabled by default
- `--no-csv`
- `--json`
- `--top`

The CLI prints:

- scan summary
- top candidate contracts
- top bounded-risk trade ideas
- diagnostics and warnings
- export file paths when requested

## Dashboard usage

Start the Flask dashboard:

```bash
python -m volarb.dashboard.app
```

Then open `http://127.0.0.1:5000`.

The dashboard includes:

- input form for ticker and thresholds
- summary cards
- residual heatmap
- candidate table
- trade idea table
- diagnostics table

## Output interpretation

- `fair_iv`: the surface-implied fair volatility estimate for the contract
- `iv_residual`: how far the market IV sits above or below the fitted surface
- `residual_z`: expiry-level robust z-score of that residual
- `dollar_edge`: market mid minus fair BSM price using the fitted fair IV
- `net_edge`: absolute dollar edge after subtracting half-spread
- `liquidity_score`: 0 to 1 heuristic combining spread, OI, and volume
- `signal_score`: `abs(residual_z) * max(net_edge, 0) * liquidity_score`

Positive `dollar_edge` means the option looks rich versus the fitted surface. Negative `dollar_edge` means it looks cheap versus the fitted surface.

## Data flow

1. Fetch a current chain snapshot with `yfinance`
2. Clean quotes and preserve rejection reasons
3. Infer per-expiry forwards from put-call parity, with spot-carry fallback
4. Transform to forward log-moneyness and total variance
5. Fit a fair IV surface
6. Predict fair IV and fair price for every contract
7. Compute residuals, z-scores, and net edge after spread
8. Apply liquidity-aware candidate filtering
9. Rank candidates and build bounded-risk vertical spreads

## Exports

CLI runs write CSV exports by default:

- `<project-root>/outputs/{ticker}_{timestamp}_candidates.csv`
- `<project-root>/outputs/{ticker}_{timestamp}_trades.csv`

When `--json` is used, these additional files are written:

- `<project-root>/outputs/{ticker}_{timestamp}_candidates.json`
- `<project-root>/outputs/{ticker}_{timestamp}_trades.json`
- `<project-root>/outputs/{ticker}_{timestamp}_diagnostics.json`

## Limitations

- `yfinance` data may be delayed, stale, incomplete, or revised
- pricing uses a European BSM approximation
- American exercise is not modeled
- dividends are approximated with a continuous dividend yield
- bid/ask execution is not guaranteed
- large residuals can reflect bad quotes instead of genuine RV
- there is no true historical backtesting in this MVP
- this tool is for research only and is not financial advice

## Roadmap

- historical backtesting
- SVI calibration
- no-arbitrage projection
- earnings and event filters
- calendar spreads
- butterflies
- portfolio Greeks
- paid-data support

## Project structure

Key modules:

- `src/volarb/data/fetcher.py`: chain fetching and normalization
- `src/volarb/data/cleaner.py`: quote quality checks and rejection reasons
- `src/volarb/pricing/black_scholes.py`: BSM pricing
- `src/volarb/pricing/implied_vol.py`: IV inversion
- `src/volarb/pricing/greeks.py`: delta, gamma, vega
- `src/volarb/surface/fitter.py`: fair IV surface fitting with fallbacks
- `src/volarb/rv/residuals.py`: fair IV, fair price, residuals, z-scores
- `src/volarb/rv/trade_builder.py`: bounded-risk vertical spread ideas
- `src/volarb/cli/main.py`: terminal scanner entrypoint
- `src/volarb/dashboard/app.py`: Flask dashboard

## Research disclaimer

This scanner is a research aid. It is not a trading system, not execution software, not a guarantee of arbitrage, and not financial advice.
