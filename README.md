# Premier League Match Prediction with News Sentiment

MSc Computer Science dissertation project (University of Birmingham, 2026).

Can machine learning predict Premier League results (home win / draw / away win) from
engineered match statistics, and does adding sentiment from news coverage help? This repo
compares **Logistic Regression, Random Forest and XGBoost** on 1,870 matches from 2021/22 to
2025/26. It then tests whether sentiment features from 12,269 Guardian articles, scored by
**VADER** and by an **LLM (Gemini)**, improve the predictions.

## Results

All models are scored by **Ranked Probability Score** (RPS, lower is better) on a
chronological hold-out set of the last 374 matches. RPS rewards well-calibrated
probabilities and respects the order of outcomes, so backing a draw when the home side wins
is penalised less than backing an away win.

| Model | Test RPS | Accuracy |
|---|---|---|
| Bet365 odds (benchmark) | **0.2069** | 48.9% |
| Random Forest | 0.2158 | 47.6% |
| XGBoost | 0.2161 | 46.5% |
| Logistic Regression | 0.2165 | 41.7% |
| Training-set class frequencies | 0.2280 | 42.5% |
| Always predict home win | 0.4385 | 42.5% |

- **The three models are statistically indistinguishable** (paired Wilcoxon tests on
  per-match RPS, p > 0.8 for every pair). All three significantly beat both naive baselines
  and are significantly worse than the betting market (Benjamini-Hochberg corrected).
- **A small core of rating features does nearly all the work.** Pi-rating difference is the
  most important feature for every model. Grouped recursive feature elimination (1-SE rule)
  keeps only 1-3 feature groups out of 66-68 for each model without a meaningful loss in
  cross-validated RPS.
- **News sentiment made no significant difference** for any model, whether scored by VADER
  or the LLM (Friedman tests: LR p = 0.81, RF p = 0.11, XGBoost p = 0.22). A likely
  confound: news coverage is very uneven across clubs, so smaller clubs often had no recent
  articles to score.
- **Draws are the persistent weak spot** (draw recall 14-19% for the tree models). Even
  the bookmaker never makes a draw its single most likely outcome on the test set.

![Grouped RFECV curve for XGBoost](results/xgboost/no_sentiment/rfecv_curve.png)

*Cross-validated RPS as feature groups are removed. The curve stays flat until only a
handful of groups remain.*

## Method

- **Data:** 1,870 matches, 97 features per match. The features are 5-match rolling
  averages of FotMob match statistics for each side (possession, passing, xG, shots, duels
  and so on), pi-ratings (Constantinou & Fenton, 2013), points from the last 5 matches,
  league position and points per game. Everything is computed only from matches played
  before kick-off.
- **Validation:** an 80/20 chronological train/test split, with `TimeSeriesSplit`
  (5 folds) for all tuning, so models are never trained on matches played after the ones
  they are evaluated on.
- **Tuning:** a 100-candidate randomised search per model, scored on RPS. It was repeated
  across 3 model seeds and 3 search seeds, and the final configuration was the one that
  recurred most across seeds. The test set is never used for selection.
- **Feature importance:** strongly correlated features (|Spearman r| > 0.7, Ward
  clustering) are permuted together. Importance is tested with one-sided t-tests and FDR
  correction, and must also clear a practical floor set by 10 injected random-noise
  features.
- **Feature selection:** grouped backward elimination with time-series cross-validation,
  reporting both the best group count and the one-standard-error choice.
- **Sentiment:** Guardian articles per club were filtered by tag rules, then by an LLM
  relevance check (24,496 → 17,425 → 12,269 articles), and scored by VADER and by Gemini
  on the same -1 to 1 scale. A team's match-level sentiment is the mean score of its
  articles in the 7 days before the match (28 days before a season opener). If there were
  no articles, the previous value is carried forward for up to 28 days. The 14 cases
  still blank after that (mostly around the 2022 World Cup break) are set to 0 (neutral).
- **Significance testing:** paired Wilcoxon signed-rank tests on per-match RPS, Friedman
  tests across the three sentiment variants, and Benjamini-Hochberg correction within each
  family of tests.

## Running it

You need **Python 3.10 or newer** and **Git**.

### 1. Download the repo

```bash
git clone https://github.com/acokeke14/Dissertation.git
cd Dissertation
```

### 2. Create a virtual environment

This keeps the project's packages separate from the rest of your system.

Windows (PowerShell):
```bash
python -m venv .venv
.venv\Scripts\activate
```

Mac/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Your prompt should now start with `(.venv)`. Run the activate line again whenever you open
a new terminal.

### 3. Install the project

```bash
pip install -e ".[dev]"
```

This installs the required packages and makes the project's code importable as
`football_predictor`. That is what the `python -m football_predictor` commands below rely on.

### 4. Check it works

```bash
pytest
```

All tests should pass within a few seconds.

### 5. Run the analysis

There are three commands, one per stage of the project:

| Command | What it does | Approx. time | Results saved to |
|---|---|---|---|
| `python -m football_predictor evaluate` | Fits the three final models, compares them with the baselines, the betting odds and each other, and tests whether sentiment helps | 1-2 min | `results/evaluation/` |
| `python -m football_predictor analyse` | For each model and sentiment variant: correlation groups, permutation importance and grouped feature elimination (RFECV) | 30-60 min | `results/<model>/<sentiment>/` |
| `python -m football_predictor search` | The seed-robustness hyperparameter search that chose each model's settings | several hours | `results/<model>/<sentiment>/search_top5_*.csv` |

If you only run one, run `evaluate`: it reproduces the main results table above.

`analyse` and `search` run every combination by default. These options narrow them down:

- `--model`: `logistic_regression`, `random_forest`, `xgboost` or `all`
- `--sentiment`: `none`, `vader`, `llm` or `all`
- `--vary` (search only): `model_seed`, `search_seed` or `both`

For example:

```bash
python -m football_predictor analyse --model random_forest --sentiment llm
python -m football_predictor search --model xgboost --sentiment none --vary model_seed
```

`python -m football_predictor --help` lists all the options.

### 6. Article pipeline (optional)

The finished per-article sentiment scores are already in `data/`, so most people can skip
this. The pipeline shows how `data/article_sentiment_scores.csv` was produced and needs
Guardian and Gemini API keys:

```bash
pip install -e ".[articles]"
# set the GUARDIAN_API_KEY and GEMINI_API_KEY environment variables, then run in order:
python -m football_predictor.articles collect   # download each club's Guardian articles
python -m football_predictor.articles filter    # LLM relevance filter
python -m football_predictor.articles vader     # VADER sentiment
python -m football_predictor.articles llm       # LLM sentiment
python -m football_predictor.articles export    # write data/article_sentiment_scores.csv
```

## Repository layout

```
data/
  model_input_full_features_with_pi_ratings.csv   final feature table (one row per match)
  betting_odds_final_file.csv                     Bet365 odds from football-data.co.uk, normalised to remove the margin
  article_sentiment_scores.csv                    per-article VADER and LLM scores (no text)
src/football_predictor/
  data.py              loading, sentiment variants, chronological split
  metrics.py           Ranked Probability Score
  models.py            the three models, search spaces and tuned settings
  search.py            seed-robustness hyperparameter search
  feature_analysis.py  correlation groups, permutation importance, grouped RFECV
  evaluation.py        baselines, model comparisons, sentiment comparison
  articles/            Guardian collection, LLM relevance filter, VADER and LLM sentiment
tests/
results/               every output in the dissertation, regenerated by this code
```

## Notes

- **Reproducibility:** rerunning reproduces the results to floating-point precision. The
  one exception: with row subsampling, XGBoost's results depend on its thread count, so the
  multi-threaded fits in `models.py` reproduce exactly only on a machine with the same
  number of CPU threads.
- **Not included:** the FotMob collection and the construction of the rolling-average,
  pi-rating, league-table and match-level sentiment features were done separately. This
  repo starts from the finished feature table. Guardian article text is not redistributed:
  `data/article_sentiment_scores.csv` keeps only URLs and scores.
- **Limitations:** a single league and about 1,870 matches; sentiment coverage is strongly
  skewed towards the biggest clubs; and the betting market uses information (team news,
  injuries) that these features don't capture.
