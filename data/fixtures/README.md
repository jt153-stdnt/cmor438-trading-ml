# CI fixtures

`treasury_yields_sample.csv` contains 320 consecutive rows of the real FRED
Treasury yield file (2025-08-22 to 2026-11-12, same eight columns, including
any holiday rows with empty yields). It is public-domain U.S. government data,
unmodified, so it can be committed and redistributed.

Tests and GitHub Actions load it through `configs/treasury_fixture.toml`, whose
split dates fall inside this range, to check the adapter's schema validation,
feature and target construction, and partitioning without downloading the full
file. Because it covers just over one year, results on it say nothing about
model quality; all reported results use the full file in `data/local/`.
