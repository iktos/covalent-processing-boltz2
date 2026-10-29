"""
Copyright (C) Iktos - All Rights Reserved

Match curated biscovalent ligands to reaction SMARTS rules.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from rdkit import Chem

from covalent_processing_boltz2.common.curation import canonicalize_smiles
from covalent_processing_boltz2.common.smarts import (
    CURATED_LIGAND_COLUMNS,
    prepare_smarts_rules,
    validate_columns,
)

LOGGER = logging.getLogger(__name__)

OUTPUT_COLUMNS = (*CURATED_LIGAND_COLUMNS, "WH_type", "rxn_smarts")


def match_dataframe(ligands: pd.DataFrame, smarts_rules: pd.DataFrame) -> pd.DataFrame:
    """Return one row for every biscovalent ligand/SMARTS match."""
    validate_columns(ligands, CURATED_LIGAND_COLUMNS, "Curated ligand CSV")
    rules = prepare_smarts_rules(smarts_rules)

    output_rows: list[dict[str, object]] = []
    unmatched_ids: list[str] = []
    for ligand in ligands.loc[:, CURATED_LIGAND_COLUMNS].itertuples(index=False):
        canonical = canonicalize_smiles(ligand.smiles, ligand.ID)
        molecule = Chem.MolFromSmiles(canonical)
        if molecule is None:  # Defensive: canonicalize_smiles already validates it.
            raise ValueError(
                f"Could not parse canonical SMILES for record {ligand.ID!r}"
            )

        matched = False
        for rule in rules.itertuples(index=False):
            if molecule.HasSubstructMatch(rule.query_molecule):
                ligand_values = {
                    column: getattr(ligand, column) for column in CURATED_LIGAND_COLUMNS
                }
                ligand_values["smiles"] = canonical
                output_rows.append(
                    {
                        **ligand_values,
                        "WH_type": rule.WH_type,
                        "rxn_smarts": rule.rxn_smarts,
                    }
                )
                matched = True

        if not matched:
            unmatched_ids.append(str(ligand.ID))

    if unmatched_ids:
        raise ValueError(
            "No SMARTS match found for ligand IDs: " + ", ".join(unmatched_ids)
        )
    return pd.DataFrame(output_rows, columns=OUTPUT_COLUMNS)


def match_csv(input_csv: Path, smarts_csv: Path, output_csv: Path) -> tuple[int, int]:
    """Read inputs, match ligands to rules, and write the output CSV."""
    resolved_paths = [path.resolve() for path in (input_csv, smarts_csv, output_csv)]
    if resolved_paths[2] in resolved_paths[:2]:
        raise ValueError("Output CSV path must differ from both input CSV paths")
    for path, label in ((input_csv, "Input CSV"), (smarts_csv, "SMARTS CSV")):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")

    ligands = pd.read_csv(input_csv)
    matches = match_dataframe(ligands, pd.read_csv(smarts_csv))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    matches.to_csv(output_csv, index=False)
    return len(ligands), len(matches)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Match biscovalent ligands to reaction SMARTS."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Path to the curated biscovalent ligand CSV.",
    )
    parser.add_argument(
        "--smarts-csv",
        type=Path,
        required=True,
        help="Path to the biscovalent reaction SMARTS CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Path at which to write the ligand/SMARTS matches.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the biscovalent SMARTS-matching command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ligand_count, match_count = match_csv(
        args.input_csv, args.smarts_csv, args.output_csv
    )
    LOGGER.info(
        "Matched %d ligands to %d SMARTS rules and wrote %s",
        ligand_count,
        match_count,
        args.output_csv,
    )


if __name__ == "__main__":
    main()
