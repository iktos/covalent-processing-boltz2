"""
Copyright (C) Iktos - All Rights Reserved

Run the complete monocovalent workflow from raw CSV to Boltz2 YAML files.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from covalent_processing_boltz2.monocovalent.apply_reactions import transform_csv
from covalent_processing_boltz2.monocovalent.curate import curate_csv
from covalent_processing_boltz2.monocovalent.export_yaml import export_csv
from covalent_processing_boltz2.monocovalent.match_smarts import match_csv

LOGGER = logging.getLogger(__name__)

DEFAULT_INPUT_CSV = Path("data/raw/complex_records.csv")
DEFAULT_SMARTS_CSV = Path("data/raw/monocovalent_smarts.csv")
DEFAULT_INTERMEDIATE_DIR = Path("data/intermediate/monocovalent")
DEFAULT_OUTPUT_DIR = Path("data/final/monocovalent")


@dataclass(frozen=True)
class PipelineResult:
    """Paths and row counts produced by a complete pipeline run."""

    curated_csv: Path
    smarts_matches_csv: Path
    reaction_products_csv: Path
    curated_rows: int
    matched_rows: int
    reaction_rows: int
    yaml_paths: tuple[Path, ...]


def run_pipeline(
    input_csv: Path = DEFAULT_INPUT_CSV,
    smarts_csv: Path = DEFAULT_SMARTS_CSV,
    intermediate_dir: Path = DEFAULT_INTERMEDIATE_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    batch_count: int | None = None,
) -> PipelineResult:
    """Execute every monocovalent step and retain all intermediate CSV files."""
    curated_csv = intermediate_dir / "curated.csv"
    smarts_matches_csv = intermediate_dir / "smarts_matches.csv"
    reaction_products_csv = intermediate_dir / "reaction_products.csv"

    LOGGER.info("Curation: creating %s", curated_csv)
    curated_rows = curate_csv(input_csv, curated_csv)

    LOGGER.info("Step 1: matching ligands to reaction SMARTS")
    matched_input_rows, matched_rows = match_csv(
        curated_csv, smarts_csv, smarts_matches_csv
    )
    if matched_input_rows != curated_rows:
        raise RuntimeError(
            "SMARTS matching read an unexpected number of curated rows: "
            f"expected {curated_rows}, got {matched_input_rows}"
        )

    LOGGER.info("Step 2: applying reactions and identifying reacting atoms")
    reaction_rows = transform_csv(smarts_matches_csv, reaction_products_csv)
    if reaction_rows != matched_rows:
        raise RuntimeError(
            "Reaction processing changed the number of matched rows: "
            f"expected {matched_rows}, got {reaction_rows}"
        )

    LOGGER.info("Step 3: exporting Boltz2 YAML files")
    yaml_paths = tuple(
        export_csv(reaction_products_csv, output_dir, batch_count=batch_count)
    )
    if len(yaml_paths) != reaction_rows:
        raise RuntimeError(
            "YAML export changed the number of reaction rows: "
            f"expected {reaction_rows}, got {len(yaml_paths)}"
        )

    return PipelineResult(
        curated_csv=curated_csv,
        smarts_matches_csv=smarts_matches_csv,
        reaction_products_csv=reaction_products_csv,
        curated_rows=curated_rows,
        matched_rows=matched_rows,
        reaction_rows=reaction_rows,
        yaml_paths=yaml_paths,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the full-pipeline command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the monocovalent workflow from the raw dataset through YAML export."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help=f"Raw complex-record CSV (default: {DEFAULT_INPUT_CSV}).",
    )
    parser.add_argument(
        "--smarts-csv",
        type=Path,
        default=DEFAULT_SMARTS_CSV,
        help=f"Reaction SMARTS CSV (default: {DEFAULT_SMARTS_CSV}).",
    )
    parser.add_argument(
        "--intermediate-dir",
        type=Path,
        default=DEFAULT_INTERMEDIATE_DIR,
        help=f"Directory for intermediate CSVs (default: {DEFAULT_INTERMEDIATE_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Base YAML output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--batches",
        type=int,
        metavar="N",
        help="Split YAML files across N sibling directories named with _batch1, etc.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the complete monocovalent command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = run_pipeline(
        input_csv=args.input_csv,
        smarts_csv=args.smarts_csv,
        intermediate_dir=args.intermediate_dir,
        output_dir=args.output_dir,
        batch_count=args.batches,
    )
    output_directories = sorted({str(path.parent) for path in result.yaml_paths})
    LOGGER.info(
        "Monocovalent use case complete: %d curated rows, %d matched reactions, "
        "%d YAML files across %d director%s",
        result.curated_rows,
        result.matched_rows,
        len(result.yaml_paths),
        len(output_directories),
        "y" if len(output_directories) == 1 else "ies",
    )


if __name__ == "__main__":
    main()
