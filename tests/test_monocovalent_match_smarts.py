"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

import pandas as pd
import pytest

from covalent_processing_boltz2.monocovalent.match_smarts import (
    OUTPUT_COLUMNS,
    match_dataframe,
    prepare_smarts_rules,
)


def _ligands() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": ["ligand-1"],
            "PDB": ["1ABC"],
            "Warhead": ["Test warhead"],
            "Ligand_chain": ["A"],
            "Ligand_position": [1],
            "Ligand_name": ["LIG"],
            "Resi_chain": ["A"],
            "Resi_posi": [145],
            "Resi_name": ["CYS"],
            "Proteins": ["P0DTD1"],
            "smiles": ["C(C)O"],
        }
    )


def _rules() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "WH_type": ["Test warhead", "Test warhead", "Other warhead"],
            "rxn_smarts": ["[#6]>>[#6]", "[#8]>>[#8]", "[#6]>>[#6]"],
        }
    )


def test_prepare_smarts_rules_splits_reaction_smarts() -> None:
    result = prepare_smarts_rules(_rules())

    assert result["WH_smarts"].tolist() == ["[#6]", "[#8]", "[#6]"]
    assert result["smarts_adduct"].tolist() == ["[#6]", "[#8]", "[#6]"]


def test_match_dataframe_emits_one_row_per_compatible_match() -> None:
    result = match_dataframe(_ligands(), _rules())

    assert result.shape == (2, 12)
    assert result.columns.tolist() == list(OUTPUT_COLUMNS)
    assert result["WH_type"].tolist() == ["Test warhead", "Test warhead"]
    assert result["smiles"].tolist() == ["CCO", "CCO"]
    assert result["rxn_smarts"].tolist() == ["[#6]>>[#6]", "[#8]>>[#8]"]


def test_match_dataframe_rejects_unmatched_ligand() -> None:
    rules = pd.DataFrame({"WH_type": ["Different type"], "rxn_smarts": ["[#6]>>[#6]"]})

    with pytest.raises(ValueError, match="ligand-1"):
        match_dataframe(_ligands(), rules)


@pytest.mark.parametrize("reaction_smarts", ["[#6]", ">>[#6]", "[#6]>>"])
def test_prepare_smarts_rules_rejects_invalid_reaction_separator(
    reaction_smarts: str,
) -> None:
    rules = pd.DataFrame({"WH_type": ["Test warhead"], "rxn_smarts": [reaction_smarts]})

    with pytest.raises(ValueError, match="exactly one"):
        prepare_smarts_rules(rules)
