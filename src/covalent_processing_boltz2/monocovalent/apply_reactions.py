"""
Copyright (C) Iktos - All Rights Reserved

Apply matched reactions and identify the monocovalent reacting atom.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from covalent_processing_boltz2.common.chemistry import (
    get_atom_name_by_map,
    run_reaction_and_map_reacting_atoms,
)

LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("smiles", "rxn_smarts", "ID")
OUTPUT_COLUMNS = ("smiles_after_reaction", "atom_id", "ID")


def transform_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Apply each row's reaction and return the downstream three-column data."""
    missing = sorted(set(REQUIRED_COLUMNS).difference(dataframe.columns))
    if missing:
        raise ValueError("Input CSV is missing required columns: " + ", ".join(missing))

    output_rows: list[dict[str, str]] = []
    for row in dataframe.loc[:, REQUIRED_COLUMNS].itertuples(index=False):
        try:
            product_smiles = run_reaction_and_map_reacting_atoms(
                row.smiles, row.rxn_smarts
            )
            atom_id = get_atom_name_by_map(product_smiles, map_number=1)
        except Exception as error:
            raise ValueError(f"Failed to process ID {row.ID!r}: {error}") from error

        output_rows.append(
            {
                "smiles_after_reaction": product_smiles,
                "atom_id": atom_id,
                "ID": row.ID,
            }
        )

    return pd.DataFrame(output_rows, columns=OUTPUT_COLUMNS)


def transform_csv(input_csv: Path, output_csv: Path) -> int:
    """Read matched reactions, transform them, and write the output CSV."""
    if input_csv.resolve() == output_csv.resolve():
        raise ValueError("Input and output CSV paths must be different")
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")

    transformed = transform_dataframe(pd.read_csv(input_csv))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    transformed.to_csv(output_csv, index=False)
    return len(transformed)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Apply matched reactions and identify reacting atoms."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Path to the monocovalent ligand/SMARTS matches CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Path at which to write reaction products and atom IDs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the reaction transformation command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    row_count = transform_csv(args.input_csv, args.output_csv)
    LOGGER.info("Wrote %d transformed rows to %s", row_count, args.output_csv)


if __name__ == "__main__":
    main()
