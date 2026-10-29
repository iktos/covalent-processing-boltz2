"""
Copyright (C) Iktos - All Rights Reserved

Export monocovalent reaction products as Boltz2 YAML input files.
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
    "SGFRKMAFPSGKVEGCMVQVTCGTTTLNGLWLDDVVYCPRHVICTSEDMLNPNYEDLLIRKSNHNF"
    "LVQAGNVQLRVIGHSMQNCVLKLKVDTANPKTPKYKFVRIQPGQTFSVLACYNGSPSGVYQCAMRPN"
    "FTIKGSFLNGSCGSVGFNIDYDCVSFCYMHHMELPTGVHAGTDLEGNFYGPFVDRQTAQAAGTDTTI"
    "TVNVLAWLYAAVINGDRWFLNRFTTTLNDFNLVAMKYNYEPLTQDHVDILGPLSAQTGIAVLDMCAS"
    "LKELLQNGMNGRTILGSALLEDEFTPFDVVRQCSGVTFQ"
)
MSA_PATH = "./data/P0DTD1_nsp5_msa.csv"
DEFAULT_OUTPUT_DIR = Path("data/final/monocovalent")
REQUIRED_COLUMNS = ("smiles_after_reaction", "atom_id", "ID")

_SAFE_LIGAND_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SAFE_ATOM_ID = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")


def _required_text(value: object, column: str, ligand_id: str) -> str:
    if pd.isna(value) or not str(value).strip():
        raise ValueError(f"Missing {column!r} for ID {ligand_id!r}")
    text = str(value).strip()
    if "\n" in text or "\r" in text:
        raise ValueError(f"Multiline {column!r} is not allowed for ID {ligand_id!r}")
    return text


def render_yaml(smiles: str, atom_id: str) -> str:
    """Render one fixed-format monocovalent Boltz2 YAML document."""
    escaped_smiles = smiles.replace("'", "''")
    return f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {SEQUENCE}
      msa: {MSA_PATH}
  - ligand:
      id: B
      smiles: '{escaped_smiles}'
constraints:
  - bond:
      atom1: [A, 145, SG]
      atom2: [B, 1, {atom_id}]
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
        raw_id = row.ID
        ligand_id = _required_text(raw_id, "ID", f"CSV row {row_number}")
        if not _SAFE_LIGAND_ID.fullmatch(ligand_id) or ligand_id in {".", ".."}:
            raise ValueError(f"ID {ligand_id!r} cannot be used as a safe YAML filename")

        smiles = _required_text(
            row.smiles_after_reaction, "smiles_after_reaction", ligand_id
        )
        atom_id = _required_text(row.atom_id, "atom_id", ligand_id)
        if not _SAFE_ATOM_ID.fullmatch(atom_id):
            raise ValueError(f"Invalid atom_id {atom_id!r} for ID {ligand_id!r}")

        ligand_ids.append(ligand_id)
        documents.append((ligand_id, render_yaml(smiles, atom_id)))

    duplicate_ids = sorted(
        ligand_id for ligand_id, count in Counter(ligand_ids).items() if count > 1
    )
    if duplicate_ids:
        raise ValueError(
            "Duplicate IDs would overwrite YAML files: " + ", ".join(duplicate_ids)
        )
    return documents


def _batch_sizes(row_count: int, batch_count: int) -> list[int]:
    if batch_count < 1:
        raise ValueError("Batch count must be a positive integer")
    if batch_count > row_count:
        raise ValueError(
            f"Batch count ({batch_count}) cannot exceed row count ({row_count})"
        )
    base_size, extra_rows = divmod(row_count, batch_count)
    return [
        base_size + (1 if batch_index < extra_rows else 0)
        for batch_index in range(batch_count)
    ]


def export_yaml_files(
    dataframe: pd.DataFrame,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    batch_count: int | None = None,
) -> list[Path]:
    """Validate and export one YAML file per dataframe row.

    Without ``batch_count``, files are written directly to ``output_dir``. With
    batching enabled, sibling directories named ``<output_dir>_batch1`` through
    ``<output_dir>_batchN`` are used.
    """
    documents = _prepare_documents(dataframe)

    if batch_count is None:
        destinations = [output_dir] * len(documents)
    else:
        directories = [
            output_dir.with_name(f"{output_dir.name}_batch{index}")
            for index in range(1, batch_count + 1)
        ]
        destinations = [
            directory
            for directory, size in zip(
                directories, _batch_sizes(len(documents), batch_count), strict=True
            )
            for _ in range(size)
        ]

    written_paths: list[Path] = []
    for (ligand_id, yaml_content), destination in zip(
        documents, destinations, strict=True
    ):
        destination.mkdir(parents=True, exist_ok=True)
        output_path = destination / f"{ligand_id}.yaml"
        output_path.write_text(yaml_content, encoding="utf-8")
        written_paths.append(output_path)
    return written_paths


def export_csv(
    input_csv: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    batch_count: int | None = None,
) -> list[Path]:
    """Read reaction products from CSV and export their YAML documents."""
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")
    return export_yaml_files(pd.read_csv(input_csv), output_dir, batch_count)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Export monocovalent reaction products as Boltz2 YAML files."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Path to the monocovalent reaction-products CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--batches",
        type=int,
        metavar="N",
        help="Split files across N sibling directories named with _batch1, etc.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the YAML export command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    written_paths = export_csv(args.input_csv, args.output_dir, args.batches)
    output_directories = sorted({str(path.parent) for path in written_paths})
    LOGGER.info(
        "Wrote %d YAML files across %d director%s: %s",
        len(written_paths),
        len(output_directories),
        "y" if len(output_directories) == 1 else "ies",
        ", ".join(output_directories),
    )


if __name__ == "__main__":
    main()
