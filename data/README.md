# Data

This project uses daily U.S. Treasury constant-maturity yields (3-month to
10-year: `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`, `DGS3`, `DGS5`, `DGS7`, `DGS10`)
from the Federal Reserve Board's H.15 release, distributed by FRED (Federal
Reserve Bank of St. Louis). It is U.S. government data in the public domain.
Full provenance, field definitions, the checksum of the analyzed copy and
known limitations are in [`../docs/DATASET_CARD.md`](../docs/DATASET_CARD.md).

## Full data (`data/local/`, not committed)

Download the CSV once and save it as `data/local/treasury_yields.csv`:

    https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO,DGS6MO,DGS1,DGS2,DGS3,DGS5,DGS7,DGS10

`data/local/` is ignored by Git. The analysis used a copy with 16,923 rows
(1962-01-02 to 2026-11-12; SHA-256 in the dataset card); FRED adds a row every business day, so a later
download can shift results slightly. `configs/treasury.toml` points to this
file, and `dsm_project.data.treasury.TreasuryYieldAdapter` validates it on load.

## CI fixture (`data/fixtures/`, committed)

`data/fixtures/treasury_yields_sample.csv` holds 320 consecutive real FRED
rows, 2025-08-22 to 2026-11-12, with the same columns as the full file. It is a
contiguous sample, not anonymized or modified, and is small enough for tests
and GitHub Actions to run without any download. `configs/treasury_fixture.toml`
uses it with split dates inside its range so all three partitions exist. It
checks the schema and transformations; it is not evidence of model quality.
