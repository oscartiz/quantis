[![Quantis · Market replay and paper trading in Rust and Python](cover.png)](https://oscartiz.github.io/#quantis)

**[Architecture](docs/architecture.md)** · [Sample data](data/sample/) · [Research limits](docs/losing-money.md) · [Full guide](GUIDE.md)

## Replay 15 minutes of BTC market data

The bundled capture lets you test the matching engine offline. The example strategy trades when two moving averages cross. It uses simulated fills and requires no exchange account.

With stable Rust and Make installed, run this from the repository root.

```sh
make smoke
```

With seed `42`, [the sample](data/sample/btc-sample.qnts) produces **3,077 events, four fills and a $2.82 simulated loss** after fees. The test compares the run with the [saved hash](tests/smoke/expected_hash.txt). Look for `smoke check passed`.

## Explore the dashboard

Install [uv](https://docs.astral.sh/uv/), then run these commands in a fresh clone. Setup also installs Git hooks.

```sh
make setup
make demo
```

Open `results/dashboard.html` to explore a separate study using daily candles.

**Paper trading and testnet only.** The engine rejects mainnet orders. See [how the research is evaluated](docs/statistical-honesty.md).
