# ML4T - Systematic Trading, End to End

[![Reader install](https://github.com/stefan-jansen/machine-learning-for-trading/actions/workflows/reader-install.yml/badge.svg?branch=main)](https://github.com/stefan-jansen/machine-learning-for-trading/actions/workflows/reader-install.yml) [![Discord](https://img.shields.io/badge/Discord-join%20the%20readers-5865F2?logo=discord&logoColor=white)](https://discord.gg/Jdh9EANngc)

**A production-grade workflow for systematic trading: from market data and a hypothesis to a costed, risk-managed strategy running in a live market.**

ML4T is six Python packages, one per stage of that workflow, and the book that derives them. The
packages are on PyPI, documented on their own, and used without the book. The book,
[*Machine Learning for Trading, 3rd Edition*](https://amzn.to/4eigy2F) by
[Stefan Jansen](https://www.linkedin.com/in/applied-ai/), runs the same process end to end on nine
markets and reports what each backtest produced, and what deploying it would take.

<p align="center">
  <a href="https://amzn.to/4eigy2F"><img src="assets/cover.png" width="38%" alt="Machine Learning for Trading, 3rd Edition"></a>
</p>

<p align="center">
  <a href="#the-workflow-and-the-six-packages">The packages</a> ·
  <a href="#nine-markets-one-process">Nine markets</a> ·
  <a href="#the-book-chapter-by-chapter">The chapters</a> ·
  <a href="#install">Install</a> ·
  <a href="#courses-and-free-live-sessions">Courses</a> ·
  <a href="https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_hero_home">ml4trading.io</a> ·
  <a href="https://discord.gg/Jdh9EANngc">Discord</a>
</p>

> **Looking for the second edition?** `git checkout second-edition`. It teaches the machine learning
> algorithms themselves, one family per chapter, some coded from scratch. This edition teaches the
> process that turns a model into a strategy you can run, so a notebook here configures a method and
> moves on. The families both cover are taught there; the methods this edition adds are only here.

---

## The Workflow, and the Six Packages

<p align="center">
  <img src="assets/workflow.png" width="90%" alt="The ML4T workflow: data infrastructure and strategy research, an evidence boundary separating tuning from evaluation, and deployment with a retrain/pause/retire feedback loop">
</p>

Quantitative research is the first half: form a hypothesis, build point-in-time features and labels,
fit models, and measure what they actually predict. Strategy implementation is the second: size
positions, charge realistic costs, overlay risk, and simulate execution. An **evidence boundary**
separates tuning from evaluation, and a feedback loop retrains, pauses, or retires a strategy as its
edge decays.

Each stage is an installable package, released on PyPI and documented at
[ml4trading.io/libraries](https://ml4trading.io/libraries/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_libraries_hub).

| Package | Stage | What it does |
|---|---|---|
| [`ml4t-data`](https://github.com/ml4t/data) | Data | Market data from 24 providers behind one interface |
| [`ml4t-engineer`](https://github.com/ml4t/engineer) | Features | Labels, alternative bars, point-in-time joins, leakage-safe datasets |
| [`ml4t-models`](https://github.com/ml4t/models) | Models | Latent factors, SDFs, direct prediction, portfolio learning |
| [`ml4t-diagnostic`](https://github.com/ml4t/diagnostic) | Evaluation | Feature validation, strategy diagnostics, Deflated Sharpe Ratio |
| [`ml4t-backtest`](https://github.com/ml4t/backtest) | Strategy | Event-driven backtesting with realistic execution |
| [`ml4t-live`](https://github.com/ml4t/live) | Deployment | Production trading with broker integrations |

```bash
pip install ml4t-data ml4t-engineer ml4t-models ml4t-diagnostic ml4t-backtest ml4t-live
```

What separates them from a general-purpose equivalent is the error each prevents: the errors
specific to quantitative trading, which a library for any other domain has no reason to guard
against. Each takes the inputs that make its guard checkable. Given a timestamp column, `ml4t-engineer` moves a
train/test split to a timestamp-group boundary, so one timestamp cannot land in both partitions.
`ml4t-diagnostic` deflates a Sharpe ratio by the number of configurations tried, which it takes as
an argument because only the caller knows how large the search was. `ml4t-backtest` ships profiles
whose execution mode is `next_bar`, so a market order fills at the following bar's open and not at
the price its own signal was computed from.

---

## Nine Markets, One Process

Nine case studies run the length of the book. Each carries one market from raw data and labels
through features, models, backtests, costs, risk overlays and a final deployment assessment, under
the same protocol. One disciplined process on nine very different markets shows where it works,
where it breaks, and why.

| Case study | Market | Frequency | Data | What it tests |
|---|---|---|---|---|
| [ETFs](case_studies/etfs/) | Multi-asset ETFs | Daily | Yahoo Finance | Cross-asset momentum and mean reversion across 100 ETFs |
| [Crypto perps](case_studies/crypto_perps_funding/) | Crypto | 8-hourly | Binance | Funding-rate carry on perpetual futures |
| [NASDAQ-100](case_studies/nasdaq100_microstructure/) | Equities | 15-min | AlgoSeek | Intraday microstructure signals against a dominant cost floor |
| [S&P 500 equity + options](case_studies/sp500_equity_option_analytics/) | Equities + options | Daily | AlgoSeek | Equity selection with implied-volatility features |
| [US firm characteristics](case_studies/us_firm_characteristics/) | Equities | Monthly | Chen-Pelger-Zhu archive | Whether ML beats long-short decile sorts on a 46-characteristic panel |
| [FX pairs](case_studies/fx_pairs/) | FX | Daily | OANDA | Carry and momentum on a small, correlated cross-section |
| [CME futures](case_studies/cme_futures/) | Futures | Daily | Databento | Term structure and roll yield across seven sectors |
| [S&P 500 options](case_studies/sp500_options/) | Options | Daily | AlgoSeek | Options-only strategies: straddles, delta-hedged positions |
| [US equities](case_studies/us_equities_panel/) | Equities | Daily | NASDAQ Data Link | Whether breadth across ~3,200 names redeems a weak per-stock edge |

Results live in each case study's run log, not in this README; open a directory to read what it
found.

---

## The Book, Chapter by Chapter

One directory per chapter, each opening with a guide that maps the chapter's sections onto the
notebooks that implement them and lists the data each one needs. The book carries no code listings,
so these guides are where a chapter's implementation lives.

Beyond the end-to-end process, this edition adds deep time-series architectures (PatchTST,
iTransformer, TSMixer, TCN, Mamba) and newer tabular and latent-factor models (TabPFN, TabM,
conditional and supervised autoencoders); full chapters on transaction costs and risk management;
a production track covering live trading, MLOps and governance; generative AI for financial research;
causal machine learning; reinforcement learning for execution and hedging; and synthetic data for
validation when history is short. Methodological rigor is a topic in its own right: walk-forward
cross-validation throughout, and the multiple-testing and overfitting problems that quietly
invalidate most backtests, with the Deflated Sharpe Ratio, the Rademacher Anti-Serum, White's
Reality Check and conformal prediction.

### Introduction

- [**1. The Process Is Your Edge**](01_process_is_edge/)

### Part I - Financial Data (2-5)

Sources, instruments and infrastructure: a taxonomy of data, raw exchange messages turned into
feature-ready bars, point-in-time fundamentals, and synthetic histories for validation.

- [**2. The Financial Data Universe**](02_financial_data_universe/)
- [**3. Market Microstructure**](03_market_microstructure/)
- [**4. Fundamental and Alternative Data**](04_fundamental_alternative_data/)
- [**5. Synthetic Financial Data**](05_synthetic_data/)

### Part II - Research Design and Feature Engineering (6-10)

Define the trading problem, then turn data into model-ready signals, and measure what any model
could learn from them.

- [**6. Strategy Research Framework**](06_strategy_definition/)
- [**7. Defining the Learning Task**](07_defining_the_learning_task/)
- [**8. Financial Feature Engineering**](08_financial_features/)
- [**9. Model-Based Feature Extraction**](09_model_based_features/)
- [**10. Text Feature Engineering**](10_text_feature_engineering/)

### Part III - Model Development (11-15)

Five model families on the same nine case studies, each building on the linear baseline.

- [**11. The ML Pipeline**](11_ml_pipeline/)
- [**12. Gradient Boosting and Advanced Tabular Models**](12_gradient_boosting/)
- [**13. Deep Learning for Time Series**](13_dl_time_series/)
- [**14. Latent Factor Models**](14_latent_factors/)
- [**15. Causal Machine Learning**](15_causal_estimation/)

### Part IV - Strategy Implementation (16-20)

From predictions to deployable strategies: simulation, portfolio construction, costs, risk and
synthesis.

- [**16. Strategy Simulation**](16_strategy_simulation/)
- [**17. Portfolio Construction**](17_portfolio_construction/)
- [**18. Transaction Costs**](18_transaction_costs/)
- [**19. Risk Management**](19_risk_management/)
- [**20. Strategy Synthesis**](20_strategy_synthesis/)

### Part V - Advanced AI (21-24)

Reinforcement learning, large language models, knowledge graphs and autonomous agents in finance.

- [**21. Reinforcement Learning for Execution and Hedging**](21_rl_execution_hedging/)
- [**22. RAG for Financial Research**](22_rag_financial_research/)
- [**23. Knowledge Graphs**](23_knowledge_graphs/)
- [**24. Autonomous Agents**](24_autonomous_agents/)

### Part VI - Production (25-26)

Algorithmic trading in production: order routing, broker integration, and the operational
infrastructure that keeps a strategy running.

- [**25. Live Trading Systems**](25_live_trading/)
- [**26. MLOps and Governance**](26_mlops_governance/)

### Conclusion

- [**27. The Systematic Edge**](27_systematic_edge/)

---

## Install

**Read [what this repository is, and what it is not](docs/what-this-is.md) first**: what reproduces
with one command, what needs real compute or licensed data, and what is not promised. Five minutes,
before you install anything.

```bash
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
cd machine-learning-for-trading
cp .env.example .env            # the defaults work as-is
uv sync
uv run python data/download_all.py --free-only
uv run python scripts/verify_installation.py
ML4T_DATA_PATH="${ML4T_DATA_PATH:-$PWD/data}" uv run jupyter lab
```

Budget about 16 GB of disk and twelve minutes for the free datasets. Everything is run from the
repository root. Every command above has a `docker compose` form in the
[installation guide](docs/installation.md#quick-start-all-platforms); do not mix the two paths.

- **[Installation](docs/installation.md)** - Linux, Windows WSL2, macOS, Docker and GPU in full,
  including which path to take on which platform and the
  [command-line primer](docs/installation.md#before-you-begin).
- **[Running notebooks](docs/running-notebooks.md)** - the first-notebook walkthrough, the
  case-study pipeline, the run log, Papermill parameters, and
  [pre-computed results](docs/running-notebooks.md#pre-computed-results-download-artifacts) if you would rather not
  retrain.
- **[Data guide](data/README.md)** - every dataset, API-key setup, the loaders, the storage tiers,
  and [how to start in 75 MB](data/README.md#free-datasets-no-api-keys) instead of 4 GB.
- **[Docker environments](envs/README.md)** - the five images and which notebooks need a
  specialized one.

Notebooks are paired [Jupytext](https://jupytext.readthedocs.io/) files: a `.py` source and a
generated `.ipynb`.

---

## Courses and Free Live Sessions

Live cohorts, one-day workshops and free sessions, all on
[Maven](https://maven.com/stefan-jansen?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_stefan_jansen). The listing below is generated daily from that schedule.

<!-- offerings:all start -->
### Machine Learning for Trading

The workflow this repository implements, taught end to end.

| When | Offering | What you leave with |
|------|----------|---------------------|
| Self-paced | [Foundations](https://maven.com/stefan-jansen/ml4t-foundations?promoCode=LL25-FOUNDATIONS&utm_source=github&utm_medium=readme&utm_campaign=foundations_self_paced&utm_content=readme_offering_ml4t_foundations) | Build the ML for Trading pipeline yourself, end to end, and the evidence to say what it does and does not establish. |
| Jan 30, 2027 | [ML for Trading in the Age of AI Agents](https://maven.com/stefan-jansen/ml4t-ai-agents?promoCode=LL25-TRADING&utm_source=github&utm_medium=readme&utm_campaign=trading_workshop_20270130&utm_content=readme_offering_ml4t_ai_agents) | Work through an ETF strategy from idea to a realistic trading simulation. |
| Feb 11 – Apr 29, 2027 | [Research to Production](https://maven.com/stefan-jansen/research-to-production?promoCode=R2P-DEC&utm_source=github&utm_medium=readme&utm_campaign=r2p_20270211&utm_content=readme_offering_research_to_production) | Take one research idea from a question to a costed, monitored strategy, with the evidence trail that makes the result checkable. |

**Free live sessions**, with the recording sent to everyone who registers: [Build ML for Trading Strategies with AI Agents](https://maven.com/p/f4e7f5?utm_source=github&utm_medium=readme&utm_campaign=lesson_f4e7f5&utm_content=readme_lesson_f4e7f5) (Thu, Jan 21, 11:00 AM ET / 16:00 UTC)

**Recent sessions**, recording free on registration: [ML for Trading, 3rd Edition: From Data to AI Agents](https://maven.com/p/71e502?utm_source=github&utm_medium=readme&utm_campaign=lesson_71e502&utm_content=readme_recording_71e502) (Dec 23) · [Open-Source Tools for ML Trading Research](https://maven.com/p/bb56cd?utm_source=github&utm_medium=readme&utm_campaign=trading_ll_20261125&utm_content=readme_recording_bb56cd) (Nov 25)

### Agentic systems

Designing multi-agent systems whose reasoning can be audited.

| When | Offering | What you leave with |
|------|----------|---------------------|
| Feb 6, 2027 | [Agent Engineering: Build, Evaluate, and Deploy AI Agents](https://maven.com/stefan-jansen/agent-engineering?promoCode=AI-AGENTS-YEAR-END&utm_source=github&utm_medium=readme&utm_campaign=agent_workshop_20270206&utm_content=readme_offering_agent_engineering) | Go from agent fundamentals to a live multi-agent system, with an evaluation harness that says whether it works. |

**Free live sessions**, with the recording sent to everyone who registers: [How to Build AI Agents with ReAct, Reflection and Planning](https://maven.com/p/c08373?utm_source=github&utm_medium=readme&utm_campaign=lesson_c08373&utm_content=readme_lesson_c08373) (Thu, Jan 7, 11:00 AM ET / 16:00 UTC)

**Recent sessions**, recording free on registration: [How to Evaluate AI Agents: From Traces to Release Decisions](https://maven.com/p/1829d6?utm_source=github&utm_medium=readme&utm_campaign=lesson_1829d6&utm_content=readme_recording_1829d6) (Dec 10)

*Between cohorts, the [**Insights** newsletter](https://insights.ml4trading.io/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home) covers the same ground weekly, source by source.*
<!-- offerings:all end -->

---

## Free Companion Resources

- **[137 primer topics](https://ml4trading.io/primer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_primer)** - one page per concept, covering what a chapter
  assumes you know: limit order book mechanics, bitemporal data models, fractional differencing,
  multiple testing, conformal prediction, the deflated Sharpe ratio, hierarchical risk parity,
  Almgren-Chriss execution, walk-forward validation. Reading them needs a free account.
- **[61 agent skills](https://ml4trading.io/agent-lab/skills/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_skills)** - task recipes for coding agents,
  each carrying the same guards against lookahead bias, leakage and multiple testing that the task
  needs when a person does it by hand. Markdown, Apache-2.0, installed from
  [`ml4t/skills`](https://github.com/ml4t/skills) by `scripts/install.sh`.
- **[Insights newsletter](https://insights.ml4trading.io/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home)** - the same ground weekly, source by source.

Each directory carries its own README: [`data/`](data/README.md),
[`utils/`](utils/README.md), [`scripts/`](scripts/README.md), [`tests/`](tests/README.md),
[`envs/`](envs/README.md), [`case_studies/`](case_studies/README.md), and one per chapter.

---

## Community and Feedback

The [ML4T Discord](https://discord.gg/Jdh9EANngc) is where readers work through the material
together: questions about a chapter or a case study, data and install problems, and what people are
building with the packages. Live-course students get their cohort channels in the same server.

Found an error or a broken link?
[Open an issue](https://github.com/stefan-jansen/machine-learning-for-trading/issues). Reader
corrections are what keeps this code current.

---

## License

Code: [MIT License](LICENSE) · Book content: © 2026 Stefan Jansen. All rights reserved.

`data/equities/market/sp500/daily_bars.parquet` is © AlgoSeek LLC, redistributed here with
AlgoSeek's permission for readers of the book. AlgoSeek retains all rights to it; cite
[algoseek.com](https://algoseek.com) as the source in anything you publish from it. The MIT license
covers the code, not this file. See [data/README.md](data/README.md#attribution).
