"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

import pandas as pd
import pytest

from covalent_processing_boltz2.monocovalent.apply_reactions import (
    OUTPUT_COLUMNS,
    transform_dataframe,
)

SULFONIC_ACID_REACTION = "[#8]~[#6:1](-[#6:14])S([#8])(=O)=O>>[#6:14]-[#6:1]-[#8]"


@pytest.mark.parametrize(
    ("record_id", "smiles", "expected_atom_id"),
    [
        (
            "CIS00002",
            "CC(C)C[C@H](NC(=O)OCc1ccc(F)cc1)C(=O)N[C@@H](C[C@@H]1CCNC1=O)"
            "C(O)S(=O)(=O)O",
            "C60",
        ),
        (
            "CIS00003",
            "CC(C)C[C@H](NC(=O)OC1CCC(C)(C)CC1)C(=O)N[C@@H](C[C@@H]1CCNC1=O)"
            "C(O)S(=O)(=O)O",
            "C69",
        ),
        (
            "CIS00005",
            "CC(C)CC(NC(=O)OCc1ccc(F)cc1)C(=O)NC(CC1CCNC1=O)C(O)S(=O)(=O)O",
            "C60",
        ),
    ],
)
def test_transform_dataframe_produces_expected_atom_ids(
    record_id: str, smiles: str, expected_atom_id: str
) -> None:
    source = pd.DataFrame(
        {"smiles": [smiles], "rxn_smarts": [SULFONIC_ACID_REACTION], "ID": [record_id]}
    )

    result = transform_dataframe(source)

    assert result.shape == (1, 3)
    assert result.columns.tolist() == list(OUTPUT_COLUMNS)
    assert result.loc[0, "ID"] == record_id
    assert result.loc[0, "atom_id"] == expected_atom_id
    assert ":1" in result.loc[0, "smiles_after_reaction"]


def test_transform_dataframe_rejects_missing_input_column() -> None:
    source = pd.DataFrame({"smiles": ["CC"], "ID": ["example"]})

    with pytest.raises(ValueError, match="rxn_smarts"):
        transform_dataframe(source)


def test_transform_dataframe_reports_failing_record_id() -> None:
    source = pd.DataFrame(
        {"smiles": ["CC"], "rxn_smarts": ["invalid"], "ID": ["example"]}
    )

    with pytest.raises(ValueError, match="example"):
        transform_dataframe(source)
