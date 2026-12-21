# Machine Learning for Trading, 3rd Edition

[![Reader install](https://github.com/stefan-jansen/machine-learning-for-trading/actions/workflows/reader-install.yml/badge.svg?branch=main)](https://github.com/stefan-jansen/machine-learning-for-trading/actions/workflows/reader-install.yml) [![Discord](https://img.shields.io/badge/Discord-join%20the%20readers-5865F2?logo=discord&logoColor=white)](https://discord.gg/Jdh9EANngc)

**Build, test, and deploy ML-driven trading strategies, from data sourcing to live execution.**

The code for [*Machine Learning for Trading, 3rd Edition*](https://amzn.to/4eigy2F) by
[Stefan Jansen](https://www.linkedin.com/in/applied-ai/): 27 chapters and nine case studies, rebuilt
from the ground up around one end-to-end workflow. How a research idea becomes a strategy you can
run, and keep running, in a live market.

<p align="center">
  <a href="https://amzn.to/4eigy2F"><img src="assets/cover.png" width="45%" alt="Machine Learning for Trading, 3rd Edition"></a>
</p>

<p align="center">
  <a href="https://amzn.to/4eigy2F">Get the book</a> ·
  <a href="https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_hero_home">ml4trading.io</a> ·
  <a href="#courses-and-workshops">Courses and free live sessions</a> ·
  <a href="https://ml4trading.io/primer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_hero_primer">137 background primers</a> ·
  <a href="#the-six-libraries">Six Python libraries</a> ·
  <a href="https://discord.gg/Jdh9EANngc">Discord</a>
</p>

**Looking for the second edition?** `git checkout second-edition` - complete, stable, and exactly
where that book describes it. It teaches the ML algorithms themselves, one family per chapter; this
edition teaches the process that turns a model into a strategy you can run. [How the two editions
divide the material](#what-the-two-editions-each-teach).

## Contents

- [The six libraries](#the-six-libraries) the notebooks are built on, each usable on its own
- [What's new in the third edition](#whats-new-in-the-third-edition)
- [Nine case studies](#nine-case-studies), the structural centerpiece of this edition
- [Courses and workshops](#courses-and-workshops)
- [The code, chapter by chapter](#the-code-chapter-by-chapter), 27 chapter guides
- [Quick start](#quick-start): install, download the data, run your first notebook
- [Companion resources](#companion-resources): primers and agent skills
- [Repository layout](#repository-layout)
- [Community](#community): the reader Discord

---

## The Six Libraries

The notebooks in this repository do not reimplement the pipeline chapter by chapter. They call six
Python packages, one per stage of the workflow, which are released on PyPI and documented
independently. `uv sync` installs all six, so if you have run the quick start you already have them;
each also installs on its own and works without the book.

| Library | Stage | What it does | Install | Source |
|---|---|---|---|---|
| [`ml4t-data`](https://ml4trading.io/docs/data/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_libraries_data) | Data | Unified market-data acquisition from 19+ providers behind one interface | `pip install ml4t-data` | [`ml4t/data`](https://github.com/ml4t/data) |
| [`ml4t-engineer`](https://ml4trading.io/docs/engineer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_libraries_engineer) | Signal | Features, labels, alternative bars, and leakage-safe dataset preparation | `pip install ml4t-engineer` | [`ml4t/engineer`](https://github.com/ml4t/engineer) |
| [`ml4t-models`](https://ml4trading.io/docs/models/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_libraries_models) | Models | Finance-native latent factors, SDFs, direct prediction, and portfolio learning | `pip install ml4t-models` | [`ml4t/models`](https://github.com/ml4t/models) |
| [`ml4t-diagnostic`](https://ml4trading.io/docs/diagnostic/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_libraries_diagnostic) | Evaluation | Feature validation, strategy diagnostics, and the Deflated Sharpe Ratio | `pip install ml4t-diagnostic` | [`ml4t/diagnostic`](https://github.com/ml4t/diagnostic) |
| [`ml4t-backtest`](https://ml4trading.io/docs/backtest/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_libraries_backtest) | Strategy | Event-driven backtesting with realistic execution | `pip install ml4t-backtest` | [`ml4t/backtest`](https://github.com/ml4t/backtest) |
| [`ml4t-live`](https://ml4trading.io/docs/live/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_libraries_live) | Deployment | Production trading with broker integrations | `pip install ml4t-live` | [`ml4t/live`](https://github.com/ml4t/live) |

What distinguishes them from a generic equivalent is the error each one is built to prevent, and
they take the inputs that make the guard checkable. Given a timestamp column, `ml4t-engineer` moves
a train/test split to a timestamp-group boundary, so one timestamp cannot land in both partitions,
and its quantile cutoffs are computed from training indices you pass rather than from the whole
panel. `ml4t-diagnostic` deflates a Sharpe ratio by the number of configurations tried, which it
takes as an argument because only the caller knows how large the search was. `ml4t-backtest` ships
profiles whose execution mode is `next_bar`, so a market order fills at the following bar's open and
not at the price its own signal was computed from.

The API reference for each, including where a guard needs an argument from you, is at
[ml4trading.io/libraries](https://ml4trading.io/libraries/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_libraries_hub).

---

## What's New in the Third Edition

The whole book traces one path: from data infrastructure and strategy research, across an *evidence boundary* that
separates tuning from evaluation, to deployment and monitoring, with a feedback loop that retrains, pauses, or
retires a strategy as its edge decays.

<p align="center">
  <img src="assets/workflow.png" width="90%" alt="The ML4T workflow: data infrastructure and strategy research, an evidence boundary separating tuning from evaluation, and deployment with a retrain/pause/retire feedback loop">
</p>

Where earlier editions moved technique by technique, the third edition runs that one process end to end, and adds
substantial new material:

- **A wider model toolkit**: from gradient boosting (XGBoost, LightGBM, CatBoost) to deep time-series architectures
  (PatchTST, iTransformer, TSMixer, TCN, Mamba) and newer tabular and latent-factor models (TabPFN, TabM, conditional
  and supervised autoencoders).
- **Dedicated strategy-design chapters**: transaction costs and risk management are now full chapters, neither of
  which existed before, joining portfolio construction and strategy synthesis so a raw signal is carried through to a
  sized, cost- and risk-aware portfolio.
- **A full production track**: live trading systems (Interactive Brokers, Alpaca, QuantConnect), MLOps and governance
  (drift detection, safe rollout, circuit breakers, feature stores, experiment tracking), and the operational reality
  of *running* strategies, not just building them.
- **Generative AI**: retrieval-augmented generation grounded in SEC filings, knowledge graphs and Graph RAG, and
  autonomous, multi-agent research systems.
- **Causal machine learning**: Double ML, Bayesian structural time series, and causal discovery for separating real
  effects from spurious correlation.
- **Reinforcement learning**: optimal execution, market making with inventory, and deep hedging.
- **Synthetic financial data**: TimeGAN, Tail-GAN, Sig-CWGAN, and diffusion-based generators for validation when
  history is short.

Methodological rigor is treated as a first-class topic rather than an afterthought. The book draws an explicit line
between exploration and confirmation, the *evidence boundary*, uses walk-forward cross-validation throughout, and
confronts the multiple-testing and overfitting problems that quietly invalidate most backtests, with tools like the
Deflated Sharpe Ratio, the Rademacher Anti-Serum, and White's Reality Check, plus conformal prediction for honest
uncertainty estimates.

The data layer moves to **Polars** for fast, expression-based manipulation, and every chapter ships in **reproducible
Docker environments** so results repeat across machines; PyTorch, LightGBM, Optuna, and Plotly round out the modeling
and visualization stack.

### What the Two Editions Each Teach

The second edition teaches the machine learning algorithms themselves, one family per chapter, some
coded from scratch: in [`13_unsupervised_learning/03_clustering_algorithms/`](https://github.com/stefan-jansen/machine-learning-for-trading/tree/second-edition/13_unsupervised_learning/03_clustering_algorithms),
`06_gaussian_mixture_models.ipynb` walks through the expectation-maximization algorithm before
fitting a mixture, and `02_kmeans_implementation.ipynb` codes k-means by hand. This third edition is
about the process that turns a model into a strategy you can run and keep running, so a notebook
here configures a method, explains why it is configured that way, and moves on. For the families
both editions cover, among them linear models, trees and gradient boosting, clustering,
dimensionality reduction and the basic network architectures, the second edition is where they are
taught; the methods this edition adds are only here. The
[primers](https://ml4trading.io/primer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_reading_path)
cover the surrounding statistics one page per concept, which is why the book itself does not reprint
the technique material now available everywhere.

### Nine Case Studies

The structural centerpiece of the third edition is **[nine case studies](case_studies/)** that run the length of the
book. ETFs, crypto
perpetuals, intraday equities, options, FX, futures, and equity factor panels are each carried through the *same*
pipeline, from raw data and labels to features, models, backtests, costs, risk overlays, and a final deployment
assessment. One disciplined process applied to nine very different markets shows where it works, where it breaks, and
why.

| Case Study                                                              | Asset Class        | Frequency | What It Explores                                                             |
|-------------------------------------------------------------------------|--------------------|-----------|------------------------------------------------------------------------------|
| [ETFs](case_studies/etfs/)                                              | Multi-asset ETFs   | Daily     | Cross-asset momentum and mean-reversion across 100 ETFs                      |
| [Crypto Perps](case_studies/crypto_perps_funding/)                      | Crypto             | 8-hourly  | Funding-rate arbitrage on perpetual futures                                  |
| [NASDAQ-100](case_studies/nasdaq100_microstructure/)                    | Equities           | 15-min    | Intraday microstructure signals from order flow and the LOB                  |
| [S&P 500 Equity + Options](case_studies/sp500_equity_option_analytics/) | Equities + Options | Daily     | Equity selection enhanced with implied-volatility features                   |
| [US Firm Characteristics](case_studies/us_firm_characteristics/)        | Equities           | Monthly   | Firm-level characteristics panel (size, value, momentum, quality)            |
| [FX Pairs](case_studies/fx_pairs/)                                      | FX                 | Daily     | Carry and momentum across major currency pairs                               |
| [CME Futures](case_studies/cme_futures/)                                | Futures            | Daily     | Term-structure and roll-yield signals across commodity and financial futures |
| [S&P 500 Options](case_studies/sp500_options/)                          | Options            | Daily     | Options-only strategies (straddles, delta-hedged positions)                  |
| [US Equities](case_studies/us_equities_panel/)                          | Equities           | Daily     | Broad cross-section of US stocks with classic factor exposures               |

---

## Courses and Workshops

Live cohorts, one-day workshops, and free sessions, all scheduled on
[Maven](https://maven.com/stefan-jansen?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_stefan_jansen). The listing below is generated daily from that schedule.

<!-- offerings:all start -->
### Machine Learning for Trading

The workflow this repository implements, taught end to end.

| When | Offering | What you leave with |
|------|----------|---------------------|
| Self-paced | [Foundations](https://maven.com/stefan-jansen/ml4t-foundations?utm_source=github&utm_medium=readme&utm_campaign=foundations_self_paced&utm_content=readme_offering_ml4t_foundations) | Build the ML for Trading pipeline yourself, end to end, and the evidence to say what it does and does not establish. |
| Jan 30, 2027 | [ML for Trading in the Age of AI Agents](https://maven.com/stefan-jansen/ml4t-ai-agents?utm_source=github&utm_medium=readme&utm_campaign=trading_workshop_20270130&utm_content=readme_offering_ml4t_ai_agents) | Work through an ETF strategy from idea to a realistic trading simulation. |
| Feb 11 – Apr 29, 2027 | [Research to Production](https://maven.com/stefan-jansen/research-to-production?utm_source=github&utm_medium=readme&utm_campaign=r2p_20270211&utm_content=readme_offering_research_to_production) | Take one research idea from a question to a costed, monitored strategy, with the evidence trail that makes the result checkable. |

**Free live sessions**, with the recording sent to everyone who registers: [ML for Trading, 3rd Edition: From Data to AI Agents](https://maven.com/p/71e502?utm_source=github&utm_medium=readme&utm_campaign=lesson_71e502&utm_content=readme_lesson_71e502) (Wed, Dec 23, 11:00 AM ET / 16:00 UTC) · [Build ML for Trading Strategies with AI Agents](https://maven.com/p/f4e7f5?utm_source=github&utm_medium=readme&utm_campaign=lesson_f4e7f5&utm_content=readme_lesson_f4e7f5) (Thu, Jan 21, 11:00 AM ET / 16:00 UTC)

**Recent sessions**, recording free on registration: [Open-Source Tools for ML Trading Research](https://maven.com/p/bb56cd?utm_source=github&utm_medium=readme&utm_campaign=trading_ll_20261125&utm_content=readme_recording_bb56cd) (Nov 25) · [Build an ML for Trading Research Workflow with AI Agents](https://maven.com/p/b7d06f?utm_source=github&utm_medium=readme&utm_campaign=trading_ll_20261118&utm_content=readme_recording_b7d06f) (Nov 18)

### Agentic systems

Designing multi-agent systems whose reasoning can be audited.

| When | Offering | What you leave with |
|------|----------|---------------------|
| Feb 6, 2027 | [Agent Engineering: Build, Evaluate, and Deploy AI Agents](https://maven.com/stefan-jansen/agent-engineering?utm_source=github&utm_medium=readme&utm_campaign=agent_workshop_20270206&utm_content=readme_offering_agent_engineering) | Go from agent fundamentals to a live multi-agent system, with an evaluation harness that says whether it works. |

**Free live sessions**, with the recording sent to everyone who registers: [How to Build AI Agents with ReAct, Reflection and Planning](https://maven.com/p/c08373?utm_source=github&utm_medium=readme&utm_campaign=lesson_c08373&utm_content=readme_lesson_c08373) (Thu, Jan 7, 11:00 AM ET / 16:00 UTC)

**Recent sessions**, recording free on registration: [How to Evaluate AI Agents: From Traces to Release Decisions](https://maven.com/p/1829d6?utm_source=github&utm_medium=readme&utm_campaign=lesson_1829d6&utm_content=readme_recording_1829d6) (Dec 10)

*Between cohorts, the [**Insights** newsletter](https://insights.ml4trading.io/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home) covers the same ground weekly, source by source.*
<!-- offerings:all end -->

---

## The Code, Chapter by Chapter

One directory per chapter, each opening with a guide that maps the chapter's sections onto the
notebooks that implement them and lists the data each one needs. The book carries no code listings,
so these guides are where a chapter's implementation lives: read a chapter, then open its directory.
An introduction and a closing chapter bookend six workflow-aligned parts.

### Introduction

| Chapter | What it covers |
|---------|----------------|
| **[1. The Process Is Your Edge](01_process_is_edge/)** | Why process discipline beats model sophistication: the ML4T workflow as a research-to-production system, regime detection on factor returns and macro indicators, and the evidence boundary that separates exploration from confirmation. |

### Part I - Financial Data (Chapters 2-5)

The markets, instruments, and infrastructure the rest of the book builds on: a taxonomy of sources, raw exchange messages turned into feature-ready bars, point-in-time fundamentals, and synthetic histories for robust validation.

| Chapter | What it covers |
|---------|----------------|
| **[2. The Financial Data Universe](02_financial_data_universe/)** | Eight asset classes surveyed, survivorship bias quantified, storage formats benchmarked (Parquet, DuckDB, kdb+, TimescaleDB), and the data-quality framework used throughout the book. |
| **[3. Market Microstructure](03_market_microstructure/)** | NASDAQ ITCH parsing, limit order book reconstruction from several sources, Lee-Ready trade classification validated, and bar-sampling methods compared; dollar bars deliver the best return normality. |
| **[4. Fundamental and Alternative Data](04_fundamental_alternative_data/)** | Point-in-time SEC EDGAR pipelines, entity resolution across identifier systems, macro and commodity fundamentals, and alternative-data evaluation including on-chain crypto and prediction markets (Kalshi, Polymarket). |
| **[5. Synthetic Financial Data](05_synthetic_data/)** | TimeGAN, Tail-GAN, Sig-CWGAN, Diffusion-TS, and LLM-based tabular generation, each evaluated through a fidelity, utility, and privacy framework. |

### Part II - Research Design and Feature Engineering (Chapters 6-10)

Define the trading problem, then turn data into model-ready signals: research design, labels, features, and the evaluation that determines what any model can learn.

| Chapter | What it covers |
|---------|----------------|
| **[6. Strategy Research Framework](06_strategy_definition/)** | Universe rules, decision schedule, cost model, evaluation protocol, and run logging. Introduces the nine case studies and the walk-forward cross-validation discipline that anchors Chapters 7 to 20. |
| **[7. Defining the Learning Task](07_defining_the_learning_task/)** | Forward-return, triple-barrier, and trend-scanning labels; information coefficients, quantile analysis, and feasibility screens; multiple-testing control with BH-FDR and the Deflated Sharpe Ratio; causal plausibility checks. |
| **[8. Financial Feature Engineering](08_financial_features/)** | Five feature families from price (momentum, reversal, volatility, liquidity, microstructure), structural and cross-instrument features, macro and calendar context, and selection with robustness testing. |
| **[9. Model-Based Feature Extraction](09_model_based_features/)** | Features from fitted models: stationarity diagnostics, Kalman filters, Fourier and wavelet spectral features, GARCH volatility, and HMM regime probabilities, all point-in-time correct. |
| **[10. Text Feature Engineering](10_text_feature_engineering/)** | Bag-of-words through transformers: TF-IDF, Word2Vec and GloVe embeddings, LSTM sequence models, FinBERT sentiment, financial NER fine-tuning, and news-return signal construction. |

### Part III - Model Development (Chapters 11-15)

Five model families applied to the same nine case studies, each building on the linear baseline.

| Chapter | What it covers |
|---------|----------------|
| **[11. The ML Pipeline](11_ml_pipeline/)** | Ridge, LASSO, and Elastic Net as the baseline every later model must beat, logistic regression for direction, SHAP interpretability, conformal prediction for uncertainty, and a comparison across all nine case studies. |
| **[12. Gradient Boosting and Advanced Tabular Models](12_gradient_boosting/)** | XGBoost, LightGBM, and CatBoost with Optuna multi-objective tuning, plus the deep tabular alternatives TabPFN and TabM. TreeSHAP explainability, and gradient boosting the strongest tabular model in most case studies. |
| **[13. Deep Learning for Time Series](13_dl_time_series/)** | LSTM, N-BEATS, PatchTST, iTransformer, TFT, TSMixer, TCN, and Mamba set against the LTSF-Linear debate, with a selection framework and cross-dataset evidence on when depth helps. |
| **[14. Latent Factor Models](14_latent_factors/)** | PCA eigenportfolios, IPCA with time-varying loadings, conditional and supervised autoencoders, adversarial SDF estimation, and yield-curve decomposition. |
| **[15. Causal Machine Learning](15_causal_estimation/)** | Double Machine Learning for isolating factor treatment effects, Bayesian Structural Time Series for event impact, and causal discovery with PCMCI, NOTEARS, and VAR-LiNGAM. |

### Part IV - Strategy Implementation (Chapters 16-20)

From predictions to deployable strategies: backtesting, portfolio construction, costs, risk, and synthesis.

| Chapter | What it covers |
|---------|----------------|
| **[16. Strategy Simulation](16_strategy_simulation/)** | Backtesting as falsification: trading-protocol specification, vectorized against event-driven engines, an ETF baseline, regime diagnostics, and overfitting control with the Deflated Sharpe Ratio, the Rademacher Anti-Serum, and White's Reality Check. |
| **[17. Portfolio Construction](17_portfolio_construction/)** | From scores to portfolios: mean-variance optimization and its pitfalls, Hierarchical Risk Parity, the Kelly criterion, conformal position sizing, deep allocation, and a controlled allocator comparison. |
| **[18. Transaction Costs](18_transaction_costs/)** | Cost taxonomy, spread estimation, market-impact calibration, execution algorithms (VWAP, TWAP, Almgren-Chriss), transaction-cost analysis, and breakeven costs that vary widely by asset class. |
| **[19. Risk Management](19_risk_management/)** | VaR and CVaR tail measurement, drawdown and path-risk controls, factor and sector decomposition, stress testing, adaptive risk overlays, deep hedging, and kill switches; overlay effectiveness turns out to be strategy-specific. |
| **[20. Strategy Synthesis](20_strategy_synthesis/)** | What nine experiments reveal about turning predictions into strategies: IC-Sharpe decorrelation, Fundamental Law diagnostics, the model-family cascade, cost-survival analysis, and holdout failure modes. |

### Part V - Advanced AI (Chapters 21-24)

Reinforcement learning, large language models, knowledge graphs, and autonomous agents for finance.

| Chapter | What it covers |
|---------|----------------|
| **[21. Reinforcement Learning for Execution and Hedging](21_rl_execution_hedging/)** | MDP formulation for finance, DQN, PPO and SAC, optimal execution, market making with inventory management, deep hedging with PFHedge, inverse RL for strategy recovery, and the sim-to-real gap. |
| **[22. RAG for Financial Research](22_rag_financial_research/)** | Retrieval-augmented generation grounded in SEC filings: ingestion, domain-specific embeddings, hybrid retrieval with re-ranking, constraint-based prompting, evaluation and failure diagnostics, and the move to agentic workflows. |
| **[23. Knowledge Graphs](23_knowledge_graphs/)** | When graphs earn their infrastructure cost: construction from SEC filings, Graph RAG for multi-hop reasoning, GNN embeddings and centrality as ML features, financial networks, and temporal-leakage prevention. |
| **[24. Autonomous Agents](24_autonomous_agents/)** | ReAct, Tree of Thoughts, and Reflexion architectures, memory systems, tool contracts, the engineering stack (LangGraph, Claude SDK), a stateful equity-research agent, multi-agent forecasting with adversarial debate, and production reliability. |

### Part VI - Production (Chapters 25-26)

Taking strategies live: trading systems and the operational infrastructure that keeps them running.

| Chapter | What it covers |
|---------|----------------|
| **[25. Live Trading Systems](25_live_trading/)** | A framework bridging research and production: Interactive Brokers and Alpaca integration, managed platforms (QuantConnect), order-lifecycle management, pipeline verification, and operational readiness. |
| **[26. MLOps and Governance](26_mlops_governance/)** | A failure taxonomy separating pipeline divergence from performance decay, drift detection, safe model rollout, circuit breakers, feature stores, and experiment tracking. |

### Conclusion

| Chapter | What it covers |
|---------|----------------|
| **[27. The Systematic Edge](27_systematic_edge/)** | The systematic philosophy, quant career paths, learning resources, research frontiers, and how to build your own edge. The closing bookend to Chapter 1: the process is the edge. |

---

## Quick Start

**New here? Read these three, in order.**

1. **[What this repository is, and what it is not](docs/what-this-is.md)** - what reproduces with
   one command, what a configuration change buys you, what needs real compute or licensed data,
   and what is not promised. Five minutes, before you install anything.
2. **[Installation](docs/installation.md)** - Linux, Windows WSL2, macOS, Docker, and GPU, in full.
3. **[Running notebooks](docs/running-notebooks.md)** - the case-study pipeline, the run log, and
   how to experiment without disturbing the downloaded results.

Everything below is typed into a terminal on your own computer, not into GitHub, and run **from the
repository root**. New to the command line? Start with
**[Before You Begin](docs/installation.md#before-you-begin)**.

### 1. Clone and install

```bash
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
cd machine-learning-for-trading
cp .env.example .env   # the defaults work as-is; nothing in it needs editing to start
```

Then pick one environment. **Option A, Docker**, carries every dependency and needs no compiler:

```bash
docker compose pull ml4t
```

**Option B, a local `uv` environment**, on macOS, Linux, or inside WSL2. Install `uv` with its own
installer, not with `pip`, which is missing or refuses to install on most current systems:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env   # the installer's own line; puts uv on PATH here and now
uv sync
```

Either path installs [the six libraries](#the-six-libraries) the notebooks call, so nothing else is
needed to import `ml4t.data`, `ml4t.engineer` or any of the rest.

Option B compiles several dependencies from source, `scikit-learn` among them, so it needs a C/C++
compiler and the Python headers: `sudo apt install build-essential python3-dev` on Ubuntu, Debian
and WSL2, `xcode-select --install` on macOS. Budget about **16 GB** of disk (11 GB environment,
4 GB free datasets, 0.9 GB of git history).

| Platform | Take | Why |
|----------|------|-----|
| Linux | either | Both paths are exercised on every release |
| macOS, Apple Silicon | **B** | Walked on real hardware before each release. Docker there earns its disk only for the twelve pre-executed `ml4t-py312` notebooks, which have no arm64 build, and Chapter 2's containerized database benchmarks |
| macOS, Intel | **A** | PyTorch publishes no macOS x86_64 wheel, so the local path cannot resolve |
| Windows | either, **inside WSL2** | Run `wsl --install -d Ubuntu` from an Administrator PowerShell, restart, then run it a second time: the first run usually installs the WSL runtime without a distribution. Then follow the Linux instructions in the Ubuntu terminal. Installing into Windows Python is unsupported and does not work |

### 2. Download data

Most notebooks need datasets. Start with the free ones, which need no API keys:

```bash
uv run python data/download_all.py --free-only
```

That fetches seven datasets, about **4 GB** and twelve minutes, almost all of it the
firm-characteristics panel first needed in Chapter 4. To start in about 75 MB and fetch it when a
chapter asks:

```bash
uv run python data/download_all.py --free-only --skip-firm-characteristics
```

On the Docker path there is no host Python: run the same command without `uv run`, in the Jupyter
Lab terminal (**File → New → Terminal**). The **[data guide](data/README.md)** documents every
dataset, API-key setup, the loaders, and the storage tiers.

**Optional: pre-computed results.** To explore the nine released Chapter 11-20 case studies without
retraining, download their verified registries, predictions, model files, and backtest artifacts:

```bash
uv run python scripts/download_artifacts.py
```

### 3. Run notebooks

First confirm the install, with the one command that answers it. It prints a
PASS or FAIL line per component and exits non-zero on any required failure:

```bash
uv run python scripts/verify_installation.py                     # Option B
docker compose run --rm ml4t python scripts/verify_installation.py   # Option A
```

Notebooks are paired [Jupytext](https://jupytext.readthedocs.io/) files, a `.py` source and a
generated `.ipynb`. `uv sync` already installed Jupyter Lab. Start it from the repository root,
on **one** of the two paths:

```bash
# Option B, local uv. Open the tokenized URL it prints, in full.
ML4T_DATA_PATH="${ML4T_DATA_PATH:-$PWD/data}" uv run jupyter lab

# Option A, Docker. Then open http://localhost:8888 in your browser, no token.
docker compose up ml4t
```

The `ML4T_DATA_PATH` prefix on the local path gives the loaders an absolute path, because Jupyter
runs each notebook with its chapter folder as the working directory and the loaders would otherwise
search inside that folder and report the datasets as missing. It keeps a value you have already
exported and defaults to this repository's `data/`. The Docker path needs no prefix: the compose
file sets the variable inside the container. See
**[running notebooks](docs/running-notebooks.md)** for the first-notebook walkthrough, case-study
pipelines, Papermill parameters, and the experiment workflow.

### Docker images

Most notebooks run on the default **ml4t** image; a few need a specialized one, and each such notebook says so in its
preamble. Full details in the **[Docker environments guide](envs/README.md)**.

| Image        | Covers                                                           | When you need it        |
|--------------|------------------------------------------------------------------|-------------------------|
| `ml4t`       | All 27 chapters + 9 case studies (CPU)                           | Default for everything  |
| `ml4t-gpu`   | Same `ml4t` image, run with the NVIDIA runtime (`--profile gpu`) | Deep-learning chapters  |
| `ml4t-py312` | Python 3.12 for signatory, esig, gensim, tfcausalimpact           | ~10 notebooks           |
| `benchmark`  | Database clients (TimescaleDB, ClickHouse, QuestDB, InfluxDB)    | Ch02 storage benchmarks |
| `rapids`     | RAPIDS cuML + LightGBM CUDA (build locally)                      | One Ch12 GPU benchmark  |

---

## Companion Resources

The [companion website](https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home) carries two more things the chapters lean on but do not
reprint, beside [the six libraries](#the-six-libraries) above.

- **[137 primers](https://ml4trading.io/primer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_primer)** are free, open explainers, one page per concept,
  covering what a chapter assumes you already know: limit order book mechanics, bitemporal data
  models, fractional differencing, multiple testing in factor research, conformal prediction, the
  deflated Sharpe ratio, hierarchical risk parity, Almgren-Chriss execution, walk-forward
  validation. Nothing to install; reading them needs a free account.
- **[61 agent skills](https://ml4trading.io/skills/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_skills)** are task recipes for coding agents, each
  carrying the same guards against lookahead bias, leakage, and multiple testing that the task needs
  when a person does it by hand. They span the research loop: building bars and triple-barrier
  labels, feature selection, purged walk-forward CV, cost models and tear sheets, position sizing,
  kill switches, live monitoring. Browsing the catalog is free; opening a skill's detail requires a
  website account. The skills themselves are Markdown, Apache-2.0, and installed from
  [`ml4t/skills`](https://github.com/ml4t/skills) by `scripts/install.sh`, which flattens them into
  whatever directory your agent reads.

---

## Repository Layout

```text
machine-learning-for-trading/
├── 01_process_is_edge/ … 27_systematic_edge/   27 chapters, Jupytext .py + .ipynb, each with a README
├── case_studies/     nine datasets carried through the full pipeline (Ch6 → Ch20)
├── data/             download scripts and loaders for every dataset      → data/README.md
├── utils/            shared config, paths, styling, modeling, and CV code → utils/README.md
├── scripts/          reader utilities (install check, notebook sync, artifacts) → scripts/README.md
├── tests/            Papermill notebook execution + unit guards, run in CI → tests/README.md
├── envs/             Dockerfiles for every image                          → envs/README.md
├── docs/             what-this-is, installation, and notebook-execution guides
├── docker-compose.yml    all Docker services
├── pyproject.toml · uv.lock    pinned dependencies (uv)
└── matplotlibrc      figure styling, auto-applied from the repo root
```

---

## Community

The ML4T Discord is where readers work through the material together: questions about a chapter or
a case study, data and install problems, and what people are building with the six libraries.
Live-course students get their cohort channels in the same server.

[Join the Discord](https://discord.gg/Jdh9EANngc).

---

## Contributing and Feedback

Found an error, a broken link, or have a suggestion? Reader corrections and questions are
welcome, and they are what keeps this code current.

- **Issues**: [open a GitHub issue](https://github.com/stefan-jansen/machine-learning-for-trading/issues)
- **Website and contact**: [ml4trading.io](https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home)

---

## License

Code: [MIT License](LICENSE) · Book content: © 2026 Stefan Jansen. All rights reserved.

`data/equities/market/sp500/daily_bars.parquet` is © AlgoSeek LLC, redistributed here with
AlgoSeek's permission for readers of the book. AlgoSeek retains all rights to it; cite
[algoseek.com](https://algoseek.com) as the source in anything you publish from it. The MIT license
covers the code, not this file. See [data/README.md](data/README.md#attribution).

<p align="center">
  <a href="https://amzn.to/4eigy2F">Get the book</a> •
  <a href="https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home">ml4trading.io</a> •
  <a href="https://github.com/stefan-jansen/machine-learning-for-trading">GitHub</a>
</p>
