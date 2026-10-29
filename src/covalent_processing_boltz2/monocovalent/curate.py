"""
Copyright (C) Iktos - All Rights Reserved

Create the curated starting dataset for the monocovalent workflow.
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

EXCLUDED_PDB_IDS = frozenset({"7JQ3", "7JQ4", "7JQ5", "7LZU"})
TARGET_PROTEIN = "P0DTD1"
TARGET_RESIDUE_POSITION = 145


def curate_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Apply the monocovalent curation rules to an input dataframe."""
    validate_columns(dataframe, additional_required=("Proteins", "Resi_posi"))
    curated = drop_unused_columns(dataframe)

    residue_positions = pd.to_numeric(curated["Resi_posi"], errors="coerce")
    keep = (
        curated["Proteins"].eq(TARGET_PROTEIN)
        & residue_positions.eq(TARGET_RESIDUE_POSITION)
        & ~curated["PDB"].isin(EXCLUDED_PDB_IDS)
    )
    curated = curated.loc[keep].copy()

    # The raw dataset contains invalid structures outside this workflow, so only
    # retained records are canonicalized. Invalid retained records still fail.
    return canonicalize_smiles_column(curated).reset_index(drop=True)


def curate_csv(input_csv: Path, output_csv: Path) -> int:
    """Read, curate, and write the monocovalent workflow's starting CSV."""
    return write_curated_csv(input_csv, output_csv, curate_dataframe)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    return build_csv_parser(
        "Create the curated starting CSV for the monocovalent workflow."
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run the use-case curation command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    records_written = curate_csv(args.input_csv, args.output_csv)
    LOGGER.info("Wrote %d curated records to %s", records_written, args.output_csv)


if __name__ == "__main__":
    main()
