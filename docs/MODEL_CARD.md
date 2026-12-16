# Model card

## Model identity

- Source revision: `main` of this repository; final results in `notebooks/05-model-selection-and-final-test.ipynb`
- Training data: FRED H.15 Treasury constant-maturity yields, 16,923 rows (1962-01-02 to 2026-11-12); SHA-256 in `docs/DATASET_CARD.md`
- Configuration: `configs/treasury.toml`
- Models: persistence forecast (`rv_63d`) for next-month volatility; student random forest classifier (100 trees, `min_samples_leaf=200`, seed 438) for high-volatility alerts
- No serialized artifact is shipped; models are refit from the notebooks.

## Intended use

A rates trader or risk manager reads a one-month-ahead estimate of 10-year
Treasury yield volatility and a high-volatility alert as one input to risk and
sizing decisions. Not for automated trading, and not for other markets or
maturities without re-validation.

## Training and selection

Features: `rv_5d`, `rv_21d`, `rv_63d`, `slope_2s10s`, `slope_3m10y`, `DGS10`.
Splits: train 1985–2012, validation 2013–2019 (all tuning and selection),
test 2020–2026 (opened once, in notebook 05), with 21-row gaps between
partitions. Baselines: persistence forecast and persistence-score alert.
Selection metrics: RMSE for forecasts; balanced accuracy at a cut-off chosen on
training data for alerts. Uncertainty: 63-day moving-block bootstrap, 90%
intervals. Final models were refit on 1985–2019.

## Evaluation (test, 2020–2026, 1,696 days)

| Output | Model | Result (90% interval) | Difference vs persistence |
|---|---|---|---|
| Forecast | persistence (`rv_63d`) | RMSE 28.6 bp/yr (20.5–34.8) | – |
| Forecast | linear regression | RMSE 28.6 (21.7–33.6) | +0.04 (−4.0 to +4.1) |
| Forecast | neural network | RMSE 28.5 (22.1–33.4) | −0.00 (−3.7 to +3.9) |
| Alert | random forest | balanced accuracy 0.75 (0.66–0.82); recall 0.72, precision 0.59 | +0.04 (−0.00 to +0.09) |
| Alert | persistence score | balanced accuracy 0.71 (0.61–0.79) | – |
| Alert | logistic regression | balanced accuracy 0.65 (0.57–0.74) | −0.06 (−0.15 to +0.04) |

527 of the 1,696 test days are high-volatility days. Year-by-year errors are in
notebook 05.

## Limitations and monitoring

Event-driven spikes (for example March 2020) are not predictable from yields
alone; there is one test period with one extreme shock; the fixed
high-volatility level makes alerts rare in calm decades. Monitor the forest's
balanced accuracy against the persistence rule over a rolling year and demote
it if it stops beating persistence; recheck the cut-off if the realized
high-volatility share drifts far from about one-third; retrain yearly.
