"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

import pandas as pd
import pytest

from covalent_processing_boltz2.common.curation import COLUMNS_TO_DROP
from covalent_processing_boltz2.monocovalent.curate import curate_dataframe


def _source_dataframe() -> pd.DataFrame:
    shared = {column: [f"unused-{column}"] * 5 for column in COLUMNS_TO_DROP}
    return pd.DataFrame(
        {
            **shared,
            "ID": ["keep", "wrong-protein", "wrong-position", "excluded", "keep-2"],
            "PDB": ["1ABC", "2ABC", "3ABC", "7JQ3", "4ABC"],
            "Proteins": ["P0DTD1", "OTHER", "P0DTD1", "P0DTD1", "P0DTD1"],
            "Resi_posi": [145, 145, 144, 145, "145"],
            "SMILES": ["C(C)O", "CC", "CCC", "C", "O=C(O)C"],
            "Ligand_name": ["A", "B", "C", "D", "E"],
        }
    )


def test_curate_dataframe_canonicalizes_and_filters_records() -> None:
    result = curate_dataframe(_source_dataframe())

    assert result["ID"].tolist() == ["keep", "keep-2"]
    assert result["smiles"].tolist() == ["CCO", "CC(=O)O"]
    assert "SMILES" not in result.columns
    assert not set(COLUMNS_TO_DROP).intersection(result.columns)


def test_curate_dataframe_rejects_a_missing_required_column() -> None:
    source = _source_dataframe().drop(columns="PDB")

    with pytest.raises(ValueError, match="PDB"):
        curate_dataframe(source)


def test_curate_dataframe_rejects_invalid_smiles() -> None:
    source = _source_dataframe()
    source.loc[0, "SMILES"] = "not-a-smiles"

    with pytest.raises(ValueError, match="Invalid SMILES.*keep"):
        curate_dataframe(source)


def test_curate_dataframe_ignores_invalid_smiles_in_ineligible_rows() -> None:
    source = _source_dataframe()
    source.loc[1, "SMILES"] = "not-a-smiles"

    result = curate_dataframe(source)

    assert result["ID"].tolist() == ["keep", "keep-2"]
