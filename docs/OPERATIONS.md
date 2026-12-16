# Operations

This project is an analysis delivered as notebooks, not a deployed service, so
it has no service-level objectives, live alerts, or on-call procedures. If the
monitor were run in production, the operating plan would be:

## Refresh

Download the FRED file daily after the H.15 release, load it through
`TreasuryYieldAdapter` (which rejects malformed or out-of-order data), and
recompute features. Retrain the alert model once a year.

## Monitoring

Track, over a rolling year: forecast RMSE against persistence, alert balanced
accuracy against the persistence-score rule, and the realized share of
high-volatility days (expected near one-third). See `docs/MODEL_CARD.md`.

## Rollback

If the random forest alert stops beating the persistence-score rule, switch to
the persistence rule, which has no fitted parameters and cannot fail through a
training bug.
