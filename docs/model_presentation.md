# Expected news coverage: results and presentation handoff

Prepared December 14, 2026. This evaluates Henry's coverage model from PR #15
(`49e5aa8`) on the refreshed July batch. It adds diagnostics and presentation material;
it does not introduce a second model implementation.

The model is useful as an exploratory comparison, but this sample does not establish
reliable prediction of individual disasters. Use it to guide investigation alongside
the observed coverage and impact measures, not as a definitive ranking of media bias.

## Slide 1 — What would expected coverage look like?

**On the slide**

- Estimate daily disaster coverage from hazard, impact, population and news volume.
- Train on July 3–24; test on July 25–31 without fitting to those later outcomes.
- Compare with a simple fixed share of each state's daily news volume.

Small caption: **14,898 training observations · 4,639 test observations.**
An observation is one state × date × hazard, not one article or one disaster.

**Speaking notes — about 50 seconds**

“Raw article counts don't tell us whether coverage is unusually low. A large state
or a busy news day may naturally have more articles. Henry built a Spark model that
estimates coverage using the hazard, recorded impacts, population and total news
volume. I evaluated it on the last seven days of July, keeping those dates out of
training. We also tested a simple comparison: assume each observation gets a fixed
share of the state's news volume, with that share learned only from the training
data. This gives us a way to check whether the more complex model adds value.”

## Slide 2 — A small improvement, with clear limits

Use [the held-out comparison chart](analysis/july2025/model/charts/01_holdout_comparison.png).
The PDF version in the same folder is suitable for slide import or printing.

**On the slide**

- All-tag count deviance improves **5.9%**; RMSE improves only **0.4%**.
- High-confidence counts show a similar pattern; RMSE is slightly worse.
- Treat unusual coverage as a prompt for review, not proof of bias.

Small caption: **Retrospective expected coverage; not a forecast of future news.**

**Speaking notes — about 60 seconds**

“The result is mixed. The model improves Poisson deviance, a measure of how well it
fits article counts, by about six percent for all disaster tags. But RMSE, which is
very sensitive to large misses, is almost unchanged. Using only high-confidence
tags doesn't solve this: its RMSE is slightly worse than the simple comparison.
About ninety percent of the model's squared error comes from July 30. This tells us
that large coverage spikes remain difficult to explain. Our takeaway is that the
pipeline supports useful comparisons and investigation, but this month's results
don't justify presenting the model as an accurate forecasting system or a bias
detector.”

## Backup material for questions

| Target | Comparator RMSE | Model RMSE | Comparator mean deviance | Model mean deviance |
| --- | ---: | ---: | ---: | ---: |
| All tags | 141.56 | 141.02 | 76.48 | 71.96 |
| High-confidence tags | 138.32 | 138.56 | 75.21 | 71.48 |

Lower is better for both metrics. RMSE is measured in articles per state-date-hazard
observation. Deviance is a count-model loss; it is **not a percentage accuracy**.
The two targets have different observed counts, so lower raw error for one target
does not establish that it is the better model. Each must be compared with its own
comparator. No statistical significance claim is made.

- [Daily errors](analysis/july2025/model/charts/02_daily_error.png): July 30 accounts
  for 89.9% of held-out squared error for either target. Both methods miss the spike.
  Across the week, tsunami and earthquake have the largest per-hazard RMSE. These
  aggregates do not establish the cause of the spike or verify individual articles.
- [Calibration](analysis/july2025/model/charts/03_calibration.png): in the highest
  prediction bin, the all-tag model predicts a mean of 215 articles versus 151
  observed; for high-confidence tags, 213 versus 136. These are group averages,
  not error bounds for an individual disaster.
- High-confidence means the project's tagging rule selected the article. It is
  not a calibrated probability that an article or location is correct.
- The model is a regularized Poisson GLM with a log link. Inputs are hazard and
  transformed news volume, damage, deaths, injuries, event count, NOAA-window
  indicator and population. There is no state one-hot feature in this run.
- Missing or incomplete news days are excluded; they are not converted to zero.
  July 1 is missing and July 2 is incomplete, so training begins July 3.
- Training and test **dates** are disjoint. The same extended disaster can span
  both windows, so this is not an event-disjoint test or evidence of generalization
  to unseen disasters. Only one month and one held-out week were evaluated.
- Same-day total news volume and retrospectively recorded NOAA impacts are inputs.
  They would not all be known at the time of a genuine future forecast. Population
  is the supplied annual estimate, not an estimate frozen to its July release date.
- GDELT hazard/location mentions are imperfect and may refer to distant events;
  absent NOAA impact is treated as zero by the existing feature code. The model's
  20 hazard categories include `unmapped_gdelt` and hazards for which the NOAA Storm
  Events source is not a comprehensive independent record. This limits interpretation.
- Spark reported a singular covariance matrix and retried with its Quasi-Newton
  solver. Fitting finished with finite predictions and the reproduced metrics, but
  coefficient interpretation and stability require further checking.

**If asked what comes next:** validate across more months and event-disjoint windows,
audit high-error article/location matches, and compare hazard-specific baselines.
A real forecast would also need features available before the prediction cutoff.
These are next steps, not completed validation.

## Reproduce the results

From a checkout containing PR #15 and this evaluation module, activate the project's
Python environment and configure Java/Spark as in the project README. Replace the
two input paths below with the extracted refreshed run and Census CSV. The output
filename must not already exist.

```sh
python -m news_and_bias.batch.model_report \
  --input /path/to/2025-07-01_2025-07-31/run-ac4f13c5e9f7482c8d5b5db7ac413002 \
  --population /path/to/co-est2025-alldata.csv \
  --output /path/to/heldout_diagnostics.json

python scripts/plot_model_report.py \
  --input docs/analysis/july2025/model/heldout_diagnostics.json \
  --output docs/analysis/july2025/model/charts
```

The first command fits a fresh model on **training rows only**, then scores the held-out
rows. It does not load the saved production model, which was refitted on the full
month. Model defaults are regularization 0.01 and maximum 50 iterations. The comparator
uses `sum(training target) / sum(training baseline)` multiplied by each test row's
baseline. The JSON includes exact metrics, date/hazard summaries and fixed calibration
bins. Spark aggregates the data; at most 5,000 rows per report table reach the driver.
The chart script is the July presentation renderer; it reads only the aggregate JSON.

Source run: `run-ac4f13c5e9f7482c8d5b5db7ac413002`.
Portable diagnostic data: [heldout_diagnostics.json](analysis/july2025/model/heldout_diagnostics.json).
Local validation used Spark 4.3.0 and Python 3.12.16. Metrics exactly reproduced both
targets' earlier held-out results; the report also reconciles grouped counts and errors.

The shared July data package is
[available in the team Drive](https://drive.google.com/file/d/1bwozk8W9ZwvUH0q5BiVQHHbYCfcT5YPA/view).
This presentation handoff was prepared with OpenAI Codex assistance; Henry's model
implementation remains the model being evaluated.
