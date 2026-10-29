"""
Copyright (C) Iktos - All Rights Reserved

Prepare the CovalentInDB subset used for affinity correlation analysis.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

DEFAULT_INPUT_CSV = Path("data/raw/CovInDB.csv")
DEFAULT_OUTPUT_CSV = Path("data/analysis/CovInDB_P0DTD1_Cys145_553entries.csv")
TARGET_PROTEIN = "P0DTD1"
TARGET_SITE = "CYS-145"
EXPECTED_RECORDS = 553
REQUIRED_COLUMNS = ("Target", "Site")


def curate_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return exact P0DTD1 and CYS-145 matches in their original order."""
    missing = [column for column in REQUIRED_COLUMNS if column not in dataframe]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}")

    keep = dataframe["Target"].eq(TARGET_PROTEIN) & dataframe["Site"].eq(TARGET_SITE)
    return dataframe.loc[keep].copy().reset_index(drop=True)


def curate_csv(
    input_csv: Path,
    output_csv: Path,
    *,
    expected_records: int | None = EXPECTED_RECORDS,
) -> int:
    """Filter the source CSV, validate its size, and write the analysis CSV."""
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")

    source = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    curated = curate_dataframe(source)
    if expected_records is not None and len(curated) != expected_records:
        raise ValueError(
            "Unexpected number of affinity records: "
            f"expected {expected_records}, found {len(curated)}"
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    curated.to_csv(output_csv, index=False)
    return len(curated)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Create the P0DTD1/CYS-145 CovalentInDB subset used for affinity "
            "correlation analysis."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help=f"Source CovalentInDB CSV (default: {DEFAULT_INPUT_CSV}).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Filtered analysis CSV (default: {DEFAULT_OUTPUT_CSV}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the affinity-data curation command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    records_written = curate_csv(args.input_csv, args.output_csv)
    LOGGER.info("Wrote %d affinity records to %s", records_written, args.output_csv)


if __name__ == "__main__":
    main()
