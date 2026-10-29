"""
Copyright (C) Iktos - All Rights Reserved

Shared operations for curating the raw complex-record dataset.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd
from rdkit import Chem

COLUMNS_TO_DROP = (
    "Column0",
    "Reaction",
    "Formula",
    "IUPAC_name",
    "InChI",
    "InChI_Key",
    "Title",
    "PM_title",
    "Year",
    "Method",
    "Resolution",
    "Abstract",
    "Classification",
    "Organism",
    "Protein_name",
)
BASE_REQUIRED_COLUMNS = frozenset((*COLUMNS_TO_DROP, "ID", "PDB", "SMILES"))


def validate_columns(
    dataframe: pd.DataFrame, additional_required: Iterable[str] = ()
) -> None:
    """Validate the raw dataset's shared and use-case-specific columns."""
    required = BASE_REQUIRED_COLUMNS.union(additional_required)
    missing = sorted(required.difference(dataframe.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}")


def drop_unused_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return a copy without the metadata columns unused by either workflow."""
    return dataframe.drop(columns=list(COLUMNS_TO_DROP)).copy()


def canonicalize_smiles(smiles: object, record_id: object) -> str:
    """Return an RDKit canonical SMILES string for one source record."""
    if pd.isna(smiles) or not str(smiles).strip():
        raise ValueError(f"Missing SMILES for record {record_id!r}")

    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"Invalid SMILES for record {record_id!r}: {smiles!r}")

    return Chem.MolToSmiles(molecule, canonical=True)


def canonicalize_smiles_column(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Replace ``SMILES`` with an RDKit-canonicalized ``smiles`` column."""
    canonical_smiles = [
        canonicalize_smiles(smiles, record_id)
        for smiles, record_id in zip(dataframe["SMILES"], dataframe["ID"], strict=True)
    ]
    result = dataframe.drop(columns="SMILES").copy()
    result["smiles"] = canonical_smiles
    return result


def curate_csv(
    input_csv: Path,
    output_csv: Path,
    transform: Callable[[pd.DataFrame], pd.DataFrame],
) -> int:
    """Apply a use-case transform to a CSV and return the records written."""
    if input_csv.resolve() == output_csv.resolve():
        raise ValueError("Input and output CSV paths must be different")
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")

    curated = transform(pd.read_csv(input_csv))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    curated.to_csv(output_csv, index=False)
    return len(curated)


def build_csv_parser(description: str) -> argparse.ArgumentParser:
    """Build the common input/output CLI used by curation steps."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Path to the raw complex_records.csv dataset.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Path at which to write the curated CSV.",
    )
    return parser
