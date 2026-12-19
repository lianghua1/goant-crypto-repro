# GoAnt Crypto Reproduction

A research implementation of the search and Mental Map mechanisms described in [GoAnt (arXiv:2609.08719v1)](https://arxiv.org/abs/2609.08719), adapted for Binance USDT perpetual-market data. This is an **independent crypto-market adaptation**, not a bit-for-bit reproduction of the paper and not a trading system.

本项目将 GoAnt 论文中的搜索与 Mental Map 机制适配到加密永续市场。它是独立研究实现，不是逐位复现，也不是可直接实盘的交易系统。

## Research status

- 13-symbol Binance USDT perpetual panel; 15-minute bars, hourly decisions, one-hour holding horizon.
- PV, PV+L2, and optional perpetual-feature configurations are kept separate.
- Explorer / Exploiter / Connector workers, UCB routing, auditable archives, development admission, and locked OOS selection are implemented.
- The fee/funding scenario uses 5 bps per taker side and settlement-event funding. **Slippage, spread, and market impact are deliberately disabled** in that scenario.
- In the reported seed-101 fee/funding batch, no candidate passed admission and the locked OOS population was empty. This is not evidence that crypto markets have no alpha; it means this setup produced no qualifying factor.
- The assumed fee is illustrative, not an account-specific rate. Funding data coverage and event semantics have limitations. See [reproduction notes](docs/REPRODUCTION.md) and [results](docs/RESULTS_seed101.md).

Curated aggregate CSV reports are in [`reports/`](reports/). Full per-candidate logs, source market data, cached data, and the downloaded full-text copy of the paper are **not** included in this public repository.

## Requirements and setup

Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:       source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
```

Place your own compatible Parquet data under the ignored `data/` directory, or edit a local copy of a TOML config. The default configs expect:

- `data/futures_all/adapted/BINANCE_<SYMBOL>USDT_15m.parquet`
- `data/bookdepth_5m/<SYMBOL>USDT-bookdepth-5m.parquet` when L2 is enabled

The original data is not redistributed. Run commands from the repository root so the relative config paths resolve correctly.

## Quick checks

```bash
python -m goant_crypto.cli --config configs/crypto_pv.toml audit --load-data
python -m goant_crypto.cli --config configs/crypto_fee_funding.toml matrix \
  --arms adaptive,static,static_matched,moving,rechart,moving_adaptive,no_map \
  --routers ucb --seeds 101 --budget 20 --last-days 60 \
  --calibration-genomes 16 --null-genomes 16 --output results/smoke
```

The small-budget run is only a smoke test, not a performance estimate. Formal-run commands and protocol details are in [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

## Costs and interpretation

The fee/funding config charges the configured taker fee on position changes, including final liquidation, and applies funding at modeled settlement events. It sets spread and impact proxies to zero. Replace these assumptions with independently verified venue/account data before interpreting costs. Do not use the research outputs as investment advice or deploy them without separate validation.

## Citation

Please cite the paper and this software when reusing the implementation. See [`CITATION.cff`](CITATION.cff) and [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

## License

Code in this repository is released under the MIT License. The paper is a separate work; see its arXiv record for its own license and terms.
