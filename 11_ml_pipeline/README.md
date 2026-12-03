# Chapter 11: The ML Pipeline

The chapter explains why the chapter moves from classical econometric concerns toward predictive modeling. It shows that
in trading, unbiased parameter recovery is often less important than stable out-of-sample forecasts, especially when
features are numerous, correlated, and noisy. The payoff for the reader is a practical reason to prefer shrinkage
methods over plain OLS when the goal is signal generation rather than coefficient inference.

## Learning Objectives

- Choose between regression and classification formulations based on how predictions will be translated into trading
  decisions
- Fit leakage-safe regularized linear models, including Ridge, LASSO, Elastic Net, and logistic regression, using
  point-in-time preprocessing and standardization
- Tune and evaluate linear models with walk-forward validation, temporal buffers, and, when needed, nested
  cross-validation to reduce selection bias
- Interpret model behavior with SHAP-based diagnostics to assess feature importance, economic plausibility, and
  stability across refits
- Construct and evaluate conformal prediction intervals or prediction sets, and monitor where coverage degrades under
  non-stationary market conditions
- Use cross-case-study evidence to judge when linear models provide a strong baseline and when weak linear signal
  motivates more flexible models

## Sections

### 11.1 From Inference to Prediction

This section explains why the chapter moves from classical econometric concerns toward predictive modeling. It shows
that in trading, unbiased parameter recovery is often less important than stable out-of-sample forecasts, especially
when features are numerous, correlated, and noisy. The payoff for the reader is a practical reason to prefer shrinkage
methods over plain OLS when the goal is signal generation rather than coefficient inference.

- [`01_ols_inference`](01_ols_inference.ipynb) — This notebook shows what classical inference looks like before we leave
  it behind. Using the same ETF features and labels as the rest of Chapter 11, we fit a statsmodels OLS model and walk
  through the full inferential toolkit: coefficient significance, Gauss-Markov diagnostics, and robust standard errors.

### 11.2 Regularized Regression

This is the chapter's technical core. It introduces Ridge, LASSO, and Elastic Net as different ways to encode
assumptions about diffuse versus sparse signal, and then connects those choices to the real mechanics of deployment:
leakage-safe standardization, hyperparameter tuning, nested validation, alternative loss functions, sample weighting,
and evaluation with IC, error metrics, and turnover. Readers should care because this section turns "linear baseline"
from a textbook concept into a full research protocol that can actually survive trading use.

- [`02_regularization_paths`](02_regularization_paths.ipynb) — This notebook compares OLS, Ridge (L2), LASSO (L1), and
  Elastic Net regression for predicting 21-day forward returns on 100 ETFs. All models share the same 8-fold
  walk-forward CV from setup.yaml, ensuring apples-to-apples comparison.
- [`04_nested_cv_hpo`](04_nested_cv_hpo.ipynb) — This notebook develops a systematic approach to hyperparameter
  selection: an alpha-grid sweep that maps the regularization landscape, followed by Optuna-based single-loop and
  nested cross-validation comparisons that quantify the inflation in single-loop performance estimates.

### 11.3 Predicting Direction with Logistic Regression

This section extends the baseline from continuous return prediction to directional and class-based setups. It shows when
classification is the more natural framing, how probabilities can be converted into positions, and why calibration,
class imbalance, and turnover matter once the model output becomes a probability rather than a return forecast. For
readers, the value is practical flexibility: the chapter makes clear that the right predictive task depends on how
forecasts will be turned into trades.

- [`03_logistic_classification`](03_logistic_classification.ipynb) — This notebook applies logistic regression to
  predict the direction of 21-day forward returns (up vs down) using the same ETF features and walk-forward folds from
  02_regularization_paths. Direction prediction is often more tractable than magnitude prediction because most trading
  decisions reduce to long/short/flat.

### 11.4 Interpreting Models with SHAP

This section argues that interpretability is part of model validation, not a cosmetic extra. It uses SHAP to connect
predictions back to features, making it possible to test whether the model is learning economically sensible
relationships, whether those relationships are stable across folds, and whether wrong high-conviction predictions point
to feature or model problems. Readers should care because the section gives them a disciplined way to distinguish
genuine signal from plausible-looking overfit.

- [`05_shap_analysis`](05_shap_analysis.ipynb) — This notebook uses SHAP (SHapley Additive exPlanations) to interpret a
  Ridge regression model trained on real ETF features from Ch8. For linear models, SHAP values decompose exactly
  into $\phi_j = \beta_j \cdot (x_j - \bar{x}_j)$, making attributions transparent and verifiable.

### 11.5 Quantifying Predictive Uncertainty

This section adds uncertainty estimation through conformal prediction, including split-conformal, adaptive conformal
inference, and conformalized quantile regression. Its importance is not just statistical: it links interval quality
directly to position sizing and risk allocation, while being honest that financial data violate exchangeability and
therefore require monitoring rather than blind trust in nominal guarantees. Readers should care because this is where
raw predictions become risk-aware forecasts.

- [`06_conformal_prediction`](06_conformal_prediction.ipynb) — This notebook demonstrates conformal prediction methods
  for generating prediction intervals with statistical coverage guarantees. Unlike classical confidence intervals that
  assume Gaussian residuals, conformal prediction provides finite-sample valid intervals under minimal assumptions (
  exchangeability).
  
### 11.6 Case Study Insights

This section broadens the chapter from method exposition to empirical judgment. It shows where linear models work well,
where they are only marginally useful, and where they largely fail, while also highlighting label sensitivity, horizon
effects, the relative strength of Ridge, and the gap between IC and net trading value once turnover enters the picture.
Readers should care because this section defines the baseline that later model chapters must beat and clarifies that
more model complexity is only justified when the linear benchmark genuinely leaves value on the table.

- [`07_case_study_insights`](07_case_study_insights.ipynb) — This notebook compares linear model results across all 9
  case studies, examining when and why regularized linear models succeed or fail across asset classes, frequencies, and
  horizons. Uses classification_metrics, coefficients, model_ic data.
- [`08_ml_backtest_intro`](08_ml_backtest_intro.ipynb) — This notebook provides a pedagogical backtest comparing
  ML-generated signals against a simple momentum baseline on the etfs case study. It demonstrates that positive IC does
  not guarantee portfolio profitability — turnover and transaction costs can destroy predictive edge.

## Running the Notebooks

```bash
# From the repository root
uv run python 11_ml_pipeline/<notebook>.py

# Test mode (reduced data via Papermill)
uv run pytest tests/test_chapter_notebooks.py -v -k "11_ml_pipeline"
```

<!-- primers start -->
## Background Primers

The methods this chapter uses, explained from scratch at [ml4trading.io/primer](https://ml4trading.io/primer/). Each primer is self-contained; the full text is free with an account.

**Foundational**

- [Hypothesis Testing and P-Values](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [The Bias-Variance Tradeoff](https://ml4trading.io/primer/the-bias-variance-tradeoff/)
- [Walk-Forward Validation for Time Series](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**Intermediate**

- [Bayesian Hyperparameter Optimization Under Temporal Dependence](https://ml4trading.io/primer/bayesian-hyperparameter-optimization-under-temporal-dependence/)
- [Classical Statistical Tests as Linear Models](https://ml4trading.io/primer/classical-statistical-tests-as-linear-models/)
- [Estimation Error and the Markowitz Curse](https://ml4trading.io/primer/estimation-error-and-the-markowitz-curse/)
- [Label Overlap: Why Your Sample Is Smaller Than You Think](https://ml4trading.io/primer/label-overlap-why-your-sample-is-smaller-than-you-think/)
- [Loss Functions, Error Metrics, and What They Hide](https://ml4trading.io/primer/loss-functions-error-metrics-and-what-they-hide/)
- [Proper Scoring Rules](https://ml4trading.io/primer/proper-scoring-rules/)
- [Proper Scoring Rules for Financial Event Forecasts](https://ml4trading.io/primer/proper-scoring-rules-for-financial-event-forecasts/)
- [Regularization Geometry: How Ridge, LASSO, and Elastic Net Actually Work](https://ml4trading.io/primer/regularization-geometry-how-ridge-lasso-and-elastic-net-actually-work/)
- [Selection Bias in Model Tuning: Why Your Best Validation Score Lies](https://ml4trading.io/primer/selection-bias-in-model-tuning-why-your-best-validation-score-lies/)
- [Uncertainty Estimation and Calibration for Deep Time-Series Models](https://ml4trading.io/primer/uncertainty-estimation-and-calibration-for-deep-time-series-models/)

**Advanced**

- [Conformal Prediction in Finance: Coverage, Exchangeability, and Drift](https://ml4trading.io/primer/conformal-prediction-in-finance-coverage-exchangeability-and-drift/)
- [Uncertainty as a Feature](https://ml4trading.io/primer/uncertainty-as-a-feature/)

<!-- primers end -->

## References

- **Alexandru Niculescu-Mizil and Rich Caruana** (2005). [Predicting good probabilities with supervised learning](https://doi.org/10.1145/1102351.1102430). *Association for Computing Machinery*.
- **Anastasios N. Angelopoulos and Stephen Bates** ( 2022). [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](http://arxiv.org/abs/2107.07511).
- **Gavin C Cawley and Nicola L C Talbot** (2010). On Over-ﬁtting in Model Selection and Subsequent Selection Bias in Performance Evaluation.
- **Harold William Kuhn et al.** (1953). [17. A Value for n-Person Games](https://doi.org/10.1515/9781400881970-018). *Princeton University Press*.
- **Harris Papadopoulos et al.** (2002). [Inductive confidence machines for regression](https://doi.org/10.1007/3-540-36755-1_29). *Springer-Verlag*.
- **Hui Zou and Trevor Hastie** ( 2005). [Regularization and Variable Selection Via the Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x). *Journal of the Royal Statistical Society Series B: Statistical Methodology*.
- **I. Elizabeth Kumar et al.** ( 2020). [Problems with Shapley-value-based explanations as feature importance measures](https://doi.org/10.48550/arXiv.2002.11097).
- **Isaac Gibbs and Emmanuel Candès** (2023). [Conformal Inference for Online Prediction with Arbitrary Distribution Shifts](https://doi.org/10.48550/arXiv.2208.08401).
- **Isaac Gibbs and Emmanuel Candès** (2021). [Adaptive Conformal Inference Under Distribution Shift](https://doi.org/10.48550/arXiv.2106.00170).
- **James O'Donovan and Gloria Yang Yu** (2024). [A Transaction Cost Perspective on Option Anomalies](https://doi.org/10.2139/ssrn.4806038).
- **Jing Lei et al.** (2017). [Distribution-Free Predictive Inference For Regression](https://doi.org/10.48550/arXiv.1604.04173).
- **Joseph Simonian** ( 2024). [Using Econometrics vs. Machine Learning: What, When, and How](https://doi.org/10.3905/jpm.2024.1.623). *The Journal of Portfolio Management*.
- **Kjersti Aas et al.** (2021). [Explaining individual predictions when features are dependent: More accurate approximations to Shapley values](https://doi.org/10.1016/j.artint.2021.103502). *Artificial Intelligence*.
- **Leo Breiman** (2001). Statistical Modeling: The Two Cultures.
- **Peter J. Huber** (1964). [Robust Estimation of a Location Parameter](https://doi.org/10.1214/aoms/1177703732). *The Annals of Mathematical Statistics*.
- [Regression Shrinkage and Selection via the Lasso on JSTOR](https://www.jstor.org/stable/2346178?if_data=e30%3D&seq=1).
- **Rina Foygel Barber et al.** ( 2023). [Conformal prediction beyond exchangeability](https://doi.org/10.1214/23-AOS2276). *The Annals of Statistics*.
- **Robert Tibshirani** (1996). [Regression Shrinkage and Selection Via the Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x). *Journal of the Royal Statistical Society: Series B (Methodological)*.
- **Ryan J. Tibshirani et al.** ( 2020). [Conformal Prediction Under Covariate Shift](https://doi.org/10.48550/arXiv.1904.06019).
- **Scott M Lundberg et al.** ( 2017). [A Unified Approach to Interpreting Model Predictions](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf). *Curran Associates, Inc.*.
- **Shihao Gu et al.** (2020). [Empirical Asset Pricing via Machine Learning](https://doi.org/10.1093/rfs/hhaa009). *The Review of Financial Studies*.
- **Sophia Sun and Rose Yu** ( 2025). [Conformal Prediction for Time-series Forecasting with Change Points](https://doi.org/10.48550/arXiv.2509.02844).
- **Sophia Sun and Rose Yu** (2024). [Copula Conformal Prediction for Multi-step Time Series Forecasting](https://doi.org/10.48550/arXiv.2212.03281).
- **Takuya Akiba et al.** (2019). [Optuna: A Next-generation Hyperparameter Optimization Framework](https://doi.org/10.48550/arXiv.1907.10902).
- **Trevor Hastie et al.** (2009). [The Elements of Statistical Learning: Data Mining, Inference, and Prediction, Second Edition](https://doi.org/10.1007/978-0-387-84858-7). *Springer-Verlag*.
- **Yaniv Romano et al.** (2019). [Conformalized Quantile Regression](https://doi.org/10.48550/arXiv.1905.03222).