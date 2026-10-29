"""
Copyright (C) Iktos - All Rights Reserved

Match curated monocovalent ligands to compatible reaction SMARTS rules.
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

LIGAND_COLUMNS = CURATED_LIGAND_COLUMNS
OUTPUT_COLUMNS = (
    "WH_type",
    "smiles",
    "ID",
    "PDB",
    "Ligand_chain",
    "Ligand_position",
    "Ligand_name",
    "Resi_chain",
    "Resi_posi",
    "Resi_name",
    "Proteins",
    "rxn_smarts",
)


def match_dataframe(ligands: pd.DataFrame, smarts_rules: pd.DataFrame) -> pd.DataFrame:
    """Return one output row for every compatible ligand/SMARTS match."""
    validate_columns(ligands, LIGAND_COLUMNS, "Curated ligand CSV")
    rules = prepare_smarts_rules(smarts_rules)

    rules_by_type = {
        wh_type: group for wh_type, group in rules.groupby("WH_type", sort=False)
    }
    output_rows: list[dict[str, object]] = []
    unmatched_ids: list[str] = []

    for ligand in ligands.loc[:, LIGAND_COLUMNS].itertuples(index=False):
        canonical = canonicalize_smiles(ligand.smiles, ligand.ID)
        molecule = Chem.MolFromSmiles(canonical)
        if molecule is None:  # Defensive: canonicalize_smiles already validates it.
            raise ValueError(
                f"Could not parse canonical SMILES for record {ligand.ID!r}"
            )

        compatible_rules = rules_by_type.get(ligand.Warhead)
        matched = False
        if compatible_rules is not None:
            for rule in compatible_rules.itertuples(index=False):
                if molecule.HasSubstructMatch(rule.query_molecule):
                    output_rows.append(
                        {
                            "WH_type": rule.WH_type,
                            "smiles": canonical,
                            "ID": ligand.ID,
                            "PDB": ligand.PDB,
                            "Ligand_chain": ligand.Ligand_chain,
                            "Ligand_position": ligand.Ligand_position,
                            "Ligand_name": ligand.Ligand_name,
                            "Resi_chain": ligand.Resi_chain,
                            "Resi_posi": ligand.Resi_posi,
                            "Resi_name": ligand.Resi_name,
                            "Proteins": ligand.Proteins,
                            "rxn_smarts": rule.rxn_smarts,
                        }
                    )
                    matched = True

        if not matched:
            unmatched_ids.append(str(ligand.ID))

    if unmatched_ids:
        raise ValueError(
            "No compatible SMARTS match found for ligand IDs: "
            + ", ".join(unmatched_ids)
        )

    return pd.DataFrame(output_rows, columns=OUTPUT_COLUMNS)


def match_csv(input_csv: Path, smarts_csv: Path, output_csv: Path) -> tuple[int, int]:
    """Read inputs, match ligands to rules, and write the output CSV.

    Returns the number of input ligand rows and output match rows.
    """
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
        description="Match monocovalent ligands to compatible reaction SMARTS."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Path to the curated monocovalent ligand CSV.",
    )
    parser.add_argument(
        "--smarts-csv",
        type=Path,
        required=True,
        help="Path to the monocovalent reaction SMARTS CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Path at which to write the ligand/SMARTS matches.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the SMARTS-matching command."""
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
