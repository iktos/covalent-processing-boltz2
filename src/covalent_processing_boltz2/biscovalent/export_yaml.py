"""
Copyright (C) Iktos - All Rights Reserved

Export biscovalent reaction products as Boltz2 YAML files.
"""

from __future__ import annotations

import argparse
import logging
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

SEQUENCE = (
    "TTIVGVKFNNGVVIAADTRSTQGPIVADKNCAKLHRISPKIWCAGAGTAADTEAVTQLI"
    "GSNIELHSLYTSREPRVVSALQMLKQHLFKYQGHIGAYLIVAGVDPTGSHLFSIDAHGS"
    "TDVGYYLSLGSGSLAAMAVLESHWKQDLTKEEAIKLASDAIQAGIWNDLGSGSNVDVCV"
    "MEIGKDAEYLRNYLTPNVREEKQKSYKFPRGTTAVLKESIVNICD"
)
BOND1_PROTEIN_ATOM = "[A, 1, OG1]"
BOND2_PROTEIN_ATOM = "[A, 1, N]"
DEFAULT_OUTPUT_DIR = Path("data/final/biscovalent")
REQUIRED_COLUMNS = (
    "ID",
    "smiles_after_reaction",
    "atom_id_1",
    "atom_id_2",
    "error",
)

_SAFE_LIGAND_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SAFE_ATOM_ID = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")


def _required_text(value: object, column: str, ligand_id: str) -> str:
    if pd.isna(value) or not str(value).strip():
        raise ValueError(f"Missing {column!r} for ID {ligand_id!r}")
    text = str(value).strip()
    if "\n" in text or "\r" in text:
        raise ValueError(f"Multiline {column!r} is not allowed for ID {ligand_id!r}")
    return text


def render_yaml(smiles: str, atom_id_1: str, atom_id_2: str) -> str:
    """Render one fixed-format biscovalent Boltz2 YAML document."""
    escaped_smiles = smiles.replace("'", "''")
    return f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {SEQUENCE}
  - ligand:
      id: B
      smiles: '{escaped_smiles}'
constraints:
  - bond:
      atom1: {BOND1_PROTEIN_ATOM}
      atom2: [B, 1, {atom_id_1}]
  - bond:
      atom1: {BOND2_PROTEIN_ATOM}
      atom2: [B, 1, {atom_id_2}]
properties:
  - affinity:
      binder: B
"""


def _prepare_documents(dataframe: pd.DataFrame) -> list[tuple[str, str]]:
    missing = sorted(set(REQUIRED_COLUMNS).difference(dataframe.columns))
    if missing:
        raise ValueError("Input CSV is missing required columns: " + ", ".join(missing))
    if dataframe.empty:
        raise ValueError("Input CSV contains no rows")

    documents: list[tuple[str, str]] = []
    ligand_ids: list[str] = []
    for row_number, row in enumerate(
        dataframe.loc[:, REQUIRED_COLUMNS].itertuples(index=False), start=2
    ):
        ligand_id = _required_text(row.ID, "ID", f"CSV row {row_number}")
        if not _SAFE_LIGAND_ID.fullmatch(ligand_id) or ligand_id in {".", ".."}:
            raise ValueError(f"ID {ligand_id!r} cannot be used as a safe YAML filename")

        if not pd.isna(row.error) and str(row.error).strip():
            raise ValueError(
                f"Cannot export ID {ligand_id!r} because reaction processing "
                f"reported an error: {str(row.error).strip()}"
            )

        smiles = _required_text(
            row.smiles_after_reaction, "smiles_after_reaction", ligand_id
        )
        atom_id_1 = _required_text(row.atom_id_1, "atom_id_1", ligand_id)
        atom_id_2 = _required_text(row.atom_id_2, "atom_id_2", ligand_id)
        for column, atom_id in (
            ("atom_id_1", atom_id_1),
            ("atom_id_2", atom_id_2),
        ):
            if not _SAFE_ATOM_ID.fullmatch(atom_id):
                raise ValueError(f"Invalid {column} {atom_id!r} for ID {ligand_id!r}")

        ligand_ids.append(ligand_id)
        documents.append((ligand_id, render_yaml(smiles, atom_id_1, atom_id_2)))

    duplicate_ids = sorted(
        ligand_id for ligand_id, count in Counter(ligand_ids).items() if count > 1
    )
    if duplicate_ids:
        raise ValueError(
            "Duplicate IDs would overwrite YAML files: " + ", ".join(duplicate_ids)
        )
    return documents


def export_yaml_files(
    dataframe: pd.DataFrame, output_dir: Path = DEFAULT_OUTPUT_DIR
) -> list[Path]:
    """Validate all rows, then write one YAML file per reaction product."""
    documents = _prepare_documents(dataframe)
    output_dir.mkdir(parents=True, exist_ok=True)

    written_paths: list[Path] = []
    for ligand_id, yaml_content in documents:
        output_path = output_dir / f"{ligand_id}.yaml"
        output_path.write_text(yaml_content, encoding="utf-8")
        written_paths.append(output_path)
    return written_paths


def export_csv(input_csv: Path, output_dir: Path = DEFAULT_OUTPUT_DIR) -> list[Path]:
    """Read the reaction-products CSV and export its YAML files."""
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")
    return export_yaml_files(pd.read_csv(input_csv), output_dir)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Export biscovalent reaction products as Boltz2 YAML files "
            f"in {DEFAULT_OUTPUT_DIR}."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Path to the biscovalent reaction-products CSV.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the biscovalent YAML export command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    written_paths = export_csv(args.input_csv)
    LOGGER.info(
        "Wrote %d YAML file%s to %s",
        len(written_paths),
        "" if len(written_paths) == 1 else "s",
        DEFAULT_OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()
