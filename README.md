<p align="center">
  <a href="https://www.tanishkyadav.me/projects/pinsight"><img src=".github/readme/banner.svg" width="100%" alt="PinSight. Risk-neutral densities of SPY same-day options, fair premiums, flow anomalies and a scheduled paper trader, built as the reference no-lookahead architecture."></a>
</p>

<p align="center">
  <a href="https://github.com/tanishhky/PinSight/actions/workflows/tests.yml"><img src="https://github.com/tanishhky/PinSight/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/static/v1?label=python&message=3.9%2B&color=2A2140&labelColor=0B0A11&style=flat-square" alt="Python 3.9+">
  <img src="https://img.shields.io/static/v1?label=data&message=free%2C%20no%20key&color=2A2140&labelColor=0B0A11&style=flat-square" alt="Free data, no key">
  <img src="https://img.shields.io/static/v1?label=trading&message=paper%20only&color=2A2140&labelColor=0B0A11&style=flat-square" alt="Paper trading only">
  <a href="https://www.tanishkyadav.me/projects/pinsight"><img src="https://img.shields.io/static/v1?label=project%20page&message=tanishkyadav.me&color=BF8A24&labelColor=0B0A11&style=flat-square" alt="Project page"></a>
</p>

<p align="center">
  <b><a href="https://www.tanishkyadav.me/projects/pinsight">Project page</a></b> ·
  <a href="./docs/research/architecture.md">Architecture</a> ·
  <a href="./docs/research/papers.md">Bibliography</a> ·
  <a href="./docs/decisions/0004-no-lookahead-bias.md">No-lookahead ADR</a>
</p>

PinSight studies zero-days-to-expiration (0DTE) options on SPY with three coupled goals:

1. **Distribution inference.** Extract the risk-neutral density implied by the 0DTE chain: Breeden-Litzenberger on an SVI-smoothed smile, cross-validated against BKM model-free moments.
2. **Fair-premium pricing.** Given that density and a contract, compute a fair premium and expected payoff, so position size follows measured edge, not gut.
3. **Unusual-flow detection.** Flag statistically anomalous flow: bursts in open interest, volume spikes in short-dated OTM contracts, IV and term-structure dislocations.

<p align="center"><img src=".github/readme/stats.svg" width="100%" alt="PinSight in numbers: three scheduled runs a day plus a continuous poll; 20 tests including a future-data injection test; four point-in-time layers."></p>

**No trading performance is claimed.** The paper trader is a research diagnostic. Its record was reset after model-error and stale-quote fixes, and it is not a track record.

> **Legal framing.** PinSight detects publicly observable anomalies in options markets. It does **not** trade on material non-public information. "Informed flow" here means statistical inference of likely-informed positioning from observable trade and quote data, the same thing flow-watching desks do every day.

## How it works

<p align="center"><img src=".github/readme/pipeline.svg" width="100%" alt="Pipeline: ingest SPY chains, store Parquet snapshots, fit the density, price contracts and score flow, paper trade. No lookahead: every read takes an explicit as_of_ts."></p>

| Component | Status |
|---|---|
| `pinsight ping`, `fetch-chain`, `list-expiries`, `inspect-chain`, `eval-flags`, `monday-workflow` | shipped |
| Yahoo Finance adapter (free, no key) | shipped |
| Polygon adapter (REST, rate-limited, telemetry) | shipped; the free tier blocks options market data |
| Parquet persistence, appended on each resnapshot | shipped |
| Observability spine (JSONL events: `obs.timed`, `obs.event`, run summary) | shipped |
| Density engine (Breeden-Litzenberger, SVI smoothing, BKM cross-check) | shipped |
| Fair-premium pricing engine | shipped |
| Flagged-contract detector and `eval-flags` backtester | shipped |
| No-lookahead paper trader (`edge_buyer`) | shipped |
| Signal layer combining density edge and flow | planned |
| Web UI | later; [Sentinel](https://github.com/tanishhky/Sentinel) is the read-only view today |

**Paper-trader discipline.** `edge_buyer` buys options the density deems underpriced and settles them at intrinsic. Two guards matter. Fills below intrinsic value (an instant arbitrage no real market offers) and non-finite fills are rejected; an earlier run's implausible six-figure return traced entirely to such garbage in-the-money quotes. And entries where the model and the market disagree by more than a set ratio, or where the spread is too wide, are skipped: losses had come from buying exactly what the model most overvalued.

## Why 0DTE

0DTE options are a large share of SPX option volume on many days, and they concentrate three properties that make research fast:

- **Pure gamma.** Hours from expiry, theta and vega are nearly zero; the price tracks the underlying through gamma, and the density at expiry is whatever the strip says.
- **Fast feedback.** A signal at 10 a.m. has its label by 4 p.m.: no multi-week holding periods, no event drift.
- **Visible flow.** Recent work (Adams, Fontaine and Ornthanalai 2024; Božović 2025) finds 0DTE flow dominated by short-horizon directional bets and dealer hedging, so anomalies stand out.

## Schedule

Three launchd jobs run on weekdays (ET):

| Job | Time | Action |
|---|---|---|
| `com.tanishk.pinsight.morning` | 09:35 | pull the nearest-expiry SPY chain, inspect, persist |
| `com.tanishk.pinsight.midday` | 12:30 | re-fetch and inspect (flow since the open) |
| `com.tanishk.pinsight.close` | 16:10 | final snapshot and `eval-flags` against the close |

US market holidays come from a calendar in `scripts/pinsight-runner.sh` (refresh it yearly).

## Install

```bash
git clone https://github.com/tanishhky/PinSight.git
cd PinSight
python3 -m venv .venv
.venv/bin/pip install -e .
./scripts/launchd/install.sh       # optional: the weekday schedule
```

On recent macOS, launchd agents cannot run code under `~/Documents/` without Full Disk Access. If the repo lives there, grant it to `/bin/bash` and the venv's `python`, and keep launchd logs outside `~/Documents/`.

## Research foundation

The annotated bibliography is in [`docs/research/papers.md`](./docs/research/papers.md).

| Theme | Anchor paper |
|---|---|
| Density from option prices | Breeden and Litzenberger (1978), the second-derivative method |
| Model-free moments | Bakshi, Kapadia and Madan (2003) |
| Volatility surface | Gatheral (2004), SVI |
| Informed trading | Easley and O'Hara (1992), PIN; Easley, López de Prado and O'Hara (2012), VPIN |
| Options informed flow | Pan and Poteshman (2006); Cao, Chen and Griffin (2005) |
| Abnormal options trades | Chesney, Crameri and Mancini (2015); Augustin, Brenner and Subrahmanyam (2019) |
| 0DTE microstructure | Adams, Fontaine and Ornthanalai (2024); Božović (2025); Vasquez et al. (2025) |

Data: Yahoo Finance via `yfinance` (primary, free), the Tradier sandbox, CBOE DataShop samples for validation, and FRED for the risk-free rate. The trade-off matrix is in [`docs/research/data_sources.md`](./docs/research/data_sources.md).

<details>
<summary><b>Repository layout</b></summary>

```
PinSight/
├── src/pinsight/
│   ├── config.py
│   ├── data/          ingestion adapters
│   ├── rnd/           risk-neutral density engine
│   ├── flow/          unusual-activity detector
│   └── pricing/       fair-premium engine
├── tests/
├── scripts/           launchd jobs and the runner
├── docs/
│   ├── research/      papers, architecture, data sources
│   └── decisions/     architecture decision records
├── logs/              runtime logs (gitignored)
└── data/              cached chains (gitignored)
```

</details>

License: not yet chosen.

<br>

<p align="center"><sub>Tanishk Yadav · MS Financial Engineering, New York University · <a href="https://www.tanishkyadav.me">tanishkyadav.me</a><br>Research software, not investment advice.</sub></p>
