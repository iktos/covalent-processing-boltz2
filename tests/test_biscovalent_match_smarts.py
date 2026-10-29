"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

import pandas as pd
import pytest

from covalent_processing_boltz2.biscovalent.match_smarts import (
    OUTPUT_COLUMNS,
    match_dataframe,
)
from covalent_processing_boltz2.common.smarts import CURATED_LIGAND_COLUMNS


def _ligand() -> pd.DataFrame:
    return pd.DataFrame(
        {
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
            "smiles": [
                "CC(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](C)C(=O)N[C@@H](CC(=O)C1(C)CO1)C(=O)O"
            ],
        }
    )


def _rules() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "WH_type": ["Epoxyketone"],
            "rxn_smarts": [
                "[#6:3]-[#6:1](=O)-[#6:2](-[#6:5])1-[#8]-[#6]-1>>"
                "[#6:3]-[#6:1](-[#8])-[#6:2](-[#6:5])(-[#6]-[#8])"
            ],
        }
    )


def test_match_dataframe_retains_ligand_and_appends_matching_rule() -> None:
    result = match_dataframe(_ligand(), _rules())

    assert result.shape == (1, 13)
    assert result.columns.tolist() == list(OUTPUT_COLUMNS)
    assert result.loc[0, "ID"] == "CIS02993"
    assert result.loc[0, "PDB"] == "4YA9"
    assert result.loc[0, "Warhead"] == "Carbonyl"
    assert result.loc[0, "WH_type"] == "Epoxyketone"
    assert result.loc[0, "rxn_smarts"] == _rules().loc[0, "rxn_smarts"]


def test_match_dataframe_recomputes_canonical_smiles() -> None:
    ligand = _ligand()
    ligand.loc[0, "smiles"] = "C(C)O"
    rules = pd.DataFrame({"WH_type": ["Alcohol"], "rxn_smarts": ["[#8]>>[#8]"]})

    result = match_dataframe(ligand, rules)

    assert result.loc[0, "smiles"] == "CCO"


def test_match_dataframe_rejects_unmatched_ligand() -> None:
    rules = pd.DataFrame({"WH_type": ["Nitrile"], "rxn_smarts": ["[C]#N>>[C]=N"]})

    with pytest.raises(ValueError, match="CIS02993"):
        match_dataframe(_ligand(), rules)


def test_output_columns_are_input_columns_plus_rule_columns() -> None:
    assert OUTPUT_COLUMNS == (*CURATED_LIGAND_COLUMNS, "WH_type", "rxn_smarts")
