"""
Copyright (C) Iktos - All Rights Reserved

Create the curated starting dataset for the biscovalent workflow.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

from covalent_processing_boltz2.common.curation import (
    build_csv_parser,
    canonicalize_smiles_column,
    drop_unused_columns,
    validate_columns,
)
from covalent_processing_boltz2.common.curation import (
    curate_csv as write_curated_csv,
)

LOGGER = logging.getLogger(__name__)

TARGET_PDB_ID = "4YA9"


def curate_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Keep and canonicalize the 4YA9 record for the biscovalent workflow."""
    validate_columns(dataframe)
    curated = drop_unused_columns(dataframe)
    curated = curated.loc[curated["PDB"].eq(TARGET_PDB_ID)].copy()

    # Canonicalize only the selected record because unrelated raw records may
    # contain structures RDKit cannot sanitize.
    return canonicalize_smiles_column(curated).reset_index(drop=True)


def curate_csv(input_csv: Path, output_csv: Path) -> int:
    """Read, curate, and write the biscovalent workflow's starting CSV."""
    return write_curated_csv(input_csv, output_csv, curate_dataframe)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    return build_csv_parser(
        "Create the curated starting CSV for the biscovalent workflow."
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the use-case curation command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    records_written = curate_csv(args.input_csv, args.output_csv)
    LOGGER.info("Wrote %d curated records to %s", records_written, args.output_csv)


if __name__ == "__main__":
    main()
