"""
Copyright (C) Iktos - All Rights Reserved

Apply matched reactions and identify the two biscovalent reacting atoms.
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
ADDED_COLUMNS = ("smiles_after_reaction", "atom_id_1", "atom_id_2", "error")


def transform_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Apply each reaction and append its product, two atom IDs, and any error."""
    missing = sorted(set(REQUIRED_COLUMNS).difference(dataframe.columns))
    if missing:
        raise ValueError("Input CSV is missing required columns: " + ", ".join(missing))

    products: list[str | None] = []
    atom_ids_1: list[str | None] = []
    atom_ids_2: list[str | None] = []
    errors: list[str] = []

    for row in dataframe.loc[:, REQUIRED_COLUMNS].itertuples(index=False):
        product: str | None = None
        atom_id_1: str | None = None
        atom_id_2: str | None = None
        row_errors: list[str] = []

        try:
            product = run_reaction_and_map_reacting_atoms(row.smiles, row.rxn_smarts)
        except Exception as error:
            row_errors.append(str(error))
        else:
            try:
                atom_id_1 = get_atom_name_by_map(product, map_number=1)
            except Exception as error:
                row_errors.append(f"atom_id_1: {error}")
            try:
                atom_id_2 = get_atom_name_by_map(product, map_number=2)
            except Exception as error:
                row_errors.append(f"atom_id_2: {error}")

        products.append(product)
        atom_ids_1.append(atom_id_1)
        atom_ids_2.append(atom_id_2)
        errors.append("; ".join(row_errors))

    result = dataframe.copy()
    result["smiles_after_reaction"] = products
    result["atom_id_1"] = atom_ids_1
    result["atom_id_2"] = atom_ids_2
    result["error"] = errors
    return result


def transform_csv(input_csv: Path, output_csv: Path) -> tuple[int, int]:
    """Transform a matched-reactions CSV and return row and error counts."""
    if input_csv.resolve() == output_csv.resolve():
        raise ValueError("Input and output CSV paths must be different")
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")

    transformed = transform_dataframe(pd.read_csv(input_csv))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    transformed.to_csv(output_csv, index=False)
    return len(transformed), int(transformed["error"].ne("").sum())


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Apply biscovalent reactions and identify mapped atoms :1 and :2."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Path to the biscovalent ligand/SMARTS matches CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Path at which to write the transformed CSV.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the biscovalent reaction command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    row_count, error_count = transform_csv(args.input_csv, args.output_csv)
    LOGGER.info(
        "Wrote %d transformed rows (%d with errors) to %s",
        row_count,
        error_count,
        args.output_csv,
    )


if __name__ == "__main__":
    main()
