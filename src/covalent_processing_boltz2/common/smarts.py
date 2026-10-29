"""
Copyright (C) Iktos - All Rights Reserved

Shared parsing and validation for reaction SMARTS reference tables.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdchem import Mol

CURATED_LIGAND_COLUMNS = (
    "ID",
    "PDB",
    "Warhead",
    "Ligand_chain",
    "Ligand_position",
    "Ligand_name",
    "Resi_chain",
    "Resi_posi",
    "Resi_name",
    "Proteins",
    "smiles",
)
SMARTS_COLUMNS = ("WH_type", "rxn_smarts")


def validate_columns(
    dataframe: pd.DataFrame, required: Sequence[str], source_name: str
) -> None:
    """Raise a source-specific error when required CSV columns are absent."""
    missing = sorted(set(required).difference(dataframe.columns))
    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: {', '.join(missing)}"
        )


def prepare_smarts_rules(smarts: pd.DataFrame) -> pd.DataFrame:
    """Split reaction SMARTS and compile their reactant-side queries."""
    validate_columns(smarts, SMARTS_COLUMNS, "SMARTS CSV")
    prepared = smarts.loc[:, SMARTS_COLUMNS].copy()

    wh_smarts: list[str] = []
    smarts_adduct: list[str] = []
    query_molecules: list[Mol] = []
    for row_number, reaction_smarts in enumerate(prepared["rxn_smarts"], start=2):
        if pd.isna(reaction_smarts):
            raise ValueError(f"Missing rxn_smarts at SMARTS CSV row {row_number}")

        parts = [part.strip() for part in str(reaction_smarts).split(">>")]
        if len(parts) != 2 or not all(parts):
            raise ValueError(
                f"rxn_smarts at SMARTS CSV row {row_number} must contain "
                "exactly one '>>' with non-empty sides"
            )

        query = Chem.MolFromSmarts(parts[0])
        if query is None:
            raise ValueError(
                f"Invalid reactant SMARTS at SMARTS CSV row {row_number}: {parts[0]!r}"
            )
        wh_smarts.append(parts[0])
        smarts_adduct.append(parts[1])
        query_molecules.append(query)

    prepared["WH_smarts"] = wh_smarts
    prepared["smarts_adduct"] = smarts_adduct
    prepared["query_molecule"] = query_molecules
    return prepared
