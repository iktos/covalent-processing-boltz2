"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from covalent_processing_boltz2.biscovalent.pipeline import run_pipeline
from covalent_processing_boltz2.common.curation import COLUMNS_TO_DROP

SOURCE_SMILES = "CC(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](C)C(=O)N[C@@H](CC(=O)C1(C)CO1)C(=O)O"
EPOXYKETONE_REACTION = (
    "[#6:3]-[#6:1](=O)-[#6:2](-[#6:5])1-[#8]-[#6]-1>>"
    "[#6:3]-[#6:1](-[#8])-[#6:2](-[#6:5])(-[#6]-[#8])"
)


def test_run_pipeline_executes_every_step_and_retains_intermediates(
    tmp_path: Path,
) -> None:
    raw_csv = tmp_path / "raw.csv"
    smarts_csv = tmp_path / "smarts.csv"
    intermediate_dir = tmp_path / "intermediate"
    output_dir = tmp_path / "final" / "biscovalent"

    dropped_values = {column: [f"unused-{column}"] for column in COLUMNS_TO_DROP}
    pd.DataFrame(
        {
            **dropped_values,
            "ID": ["CIS02993"],
            "PDB": ["4YA9"],
            "Warhead": ["Carbonyl"],
            "Ligand_chain": ["c"],
            "Ligand_position": [4],
            "Ligand_name": ["ASJ"],
            "Resi_chain": ["H"],
            "Resi_posi": [1],
            "Resi_name": ["THR"],
            "Proteins": ["P25043"],
            "SMILES": [SOURCE_SMILES],
        }
    ).to_csv(raw_csv, index=False)
    pd.DataFrame(
        {
            "WH_type": ["Epoxyketone"],
            "rxn_smarts": [EPOXYKETONE_REACTION],
        }
    ).to_csv(smarts_csv, index=False)

    result = run_pipeline(raw_csv, smarts_csv, intermediate_dir, output_dir)

    assert result.curated_rows == 1
    assert result.matched_rows == 1
    assert result.reaction_rows == 1
    assert result.curated_csv.is_file()
    assert result.smarts_matches_csv.is_file()
    assert result.reaction_products_csv.is_file()
    assert result.yaml_paths == (output_dir / "CIS02993.yaml",)
    yaml_content = result.yaml_paths[0].read_text(encoding="utf-8")
    assert "atom1: [A, 1, OG1]\n      atom2: [B, 1, C60]" in yaml_content
    assert "atom1: [A, 1, N]\n      atom2: [B, 1, C61]" in yaml_content
