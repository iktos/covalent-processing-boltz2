"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

import pandas as pd
import pytest

from covalent_processing_boltz2.biscovalent.apply_reactions import (
    ADDED_COLUMNS,
    transform_dataframe,
)

SOURCE_SMILES = "CC(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](C)C(=O)N[C@@H](CC(=O)C1(C)CO1)C(=O)O"
EPOXYKETONE_REACTION = (
    "[#6:3]-[#6:1](=O)-[#6:2](-[#6:5])1-[#8]-[#6]-1>>"
    "[#6:3]-[#6:1](-[#8])-[#6:2](-[#6:5])(-[#6]-[#8])"
)


def _matched_ligand() -> pd.DataFrame:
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
            "smiles": [SOURCE_SMILES],
            "WH_type": ["Epoxyketone"],
            "rxn_smarts": [EPOXYKETONE_REACTION],
        }
    )


def test_transform_dataframe_appends_product_and_both_atom_ids() -> None:
    source = _matched_ligand()

    result = transform_dataframe(source)

    assert result.shape == (1, 17)
    assert result.columns.tolist() == [*source.columns, *ADDED_COLUMNS]
    assert result.loc[0, "ID"] == "CIS02993"
    assert result.loc[0, "atom_id_1"] == "C60"
    assert result.loc[0, "atom_id_2"] == "C61"
    assert result.loc[0, "error"] == ""
    assert ":1" in result.loc[0, "smiles_after_reaction"]
    assert ":2" in result.loc[0, "smiles_after_reaction"]


def test_transform_dataframe_retains_failed_row_and_records_error() -> None:
    source = _matched_ligand()
    source.loc[0, "rxn_smarts"] = "invalid"

    result = transform_dataframe(source)

    assert len(result) == 1
    assert pd.isna(result.loc[0, "smiles_after_reaction"])
    assert pd.isna(result.loc[0, "atom_id_1"])
    assert pd.isna(result.loc[0, "atom_id_2"])
    assert result.loc[0, "error"]


def test_transform_dataframe_rejects_missing_input_column() -> None:
    source = _matched_ligand().drop(columns="rxn_smarts")

    with pytest.raises(ValueError, match="rxn_smarts"):
        transform_dataframe(source)
