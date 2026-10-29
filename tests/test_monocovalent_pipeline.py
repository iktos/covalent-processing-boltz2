"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from covalent_processing_boltz2.common.curation import COLUMNS_TO_DROP
from covalent_processing_boltz2.monocovalent.pipeline import run_pipeline

SULFONIC_ACID_REACTION = "[#8]~[#6:1](-[#6:14])S([#8])(=O)=O>>[#6:14]-[#6:1]-[#8]"
SOURCE_SMILES = (
    "CC(C)C[C@H](NC(=O)OCc1ccc(F)cc1)C(=O)N[C@@H](C[C@@H]1CCNC1=O)C(O)S(=O)(=O)O"
)


def test_run_pipeline_executes_every_step_and_retains_intermediates(
    tmp_path: Path,
) -> None:
    raw_csv = tmp_path / "raw.csv"
    smarts_csv = tmp_path / "smarts.csv"
    intermediate_dir = tmp_path / "intermediate"
    output_dir = tmp_path / "final" / "monocovalent"

    dropped_values = {column: [f"unused-{column}"] for column in COLUMNS_TO_DROP}
    pd.DataFrame(
        {
            **dropped_values,
            "ID": ["CIS00002"],
            "PDB": ["7LZW"],
            "Warhead": ["Sulfonic acid"],
            "Ligand_chain": ["A"],
            "Ligand_position": [401],
            "Ligand_name": ["YLM"],
            "Resi_chain": ["A"],
            "Resi_posi": [145],
            "Resi_name": ["CYS"],
            "Proteins": ["P0DTD1"],
            "SMILES": [SOURCE_SMILES],
        }
    ).to_csv(raw_csv, index=False)
    pd.DataFrame(
        {
            "WH_type": ["Sulfonic acid"],
            "rxn_smarts": [SULFONIC_ACID_REACTION],
        }
    ).to_csv(smarts_csv, index=False)

    result = run_pipeline(raw_csv, smarts_csv, intermediate_dir, output_dir)

    assert result.curated_rows == 1
    assert result.matched_rows == 1
    assert result.reaction_rows == 1
    assert result.curated_csv.is_file()
    assert result.smarts_matches_csv.is_file()
    assert result.reaction_products_csv.is_file()
    assert result.yaml_paths == (output_dir / "CIS00002.yaml",)
    yaml_content = result.yaml_paths[0].read_text(encoding="utf-8")
    assert "atom2: [B, 1, C60]" in yaml_content
