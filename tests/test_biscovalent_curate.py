"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

import pandas as pd
import pytest

from covalent_processing_boltz2.biscovalent.curate import curate_dataframe
from covalent_processing_boltz2.common.curation import COLUMNS_TO_DROP


def _source_dataframe() -> pd.DataFrame:
    rows = 2
    dropped = {column: [f"unused-{column}"] * rows for column in COLUMNS_TO_DROP}
    return pd.DataFrame(
        {
            **dropped,
            "ID": ["selected", "other"],
            "PDB": ["4YA9", "1ABC"],
            "Warhead": ["A", "B"],
            "Ligand_chain": ["A", "B"],
            "Ligand_position": [1, 2],
            "Ligand_name": ["LIG", "ALT"],
            "Resi_chain": ["A", "B"],
            "Resi_posi": [145, 10],
            "Resi_name": ["CYS", "SER"],
            "Proteins": ["P0DTD1", "OTHER"],
            "SMILES": ["C(C)O", "not-a-smiles"],
        }
    )


def test_curate_dataframe_keeps_only_4ya9_and_canonicalizes_smiles() -> None:
    result = curate_dataframe(_source_dataframe())

    assert result.shape == (1, 11)
    assert result.loc[0, "ID"] == "selected"
    assert result.loc[0, "PDB"] == "4YA9"
    assert result.loc[0, "smiles"] == "CCO"
    assert "SMILES" not in result.columns
    assert not set(COLUMNS_TO_DROP).intersection(result.columns)


def test_curate_dataframe_rejects_invalid_selected_smiles() -> None:
    source = _source_dataframe()
    source.loc[0, "SMILES"] = "not-a-smiles"

    with pytest.raises(ValueError, match="Invalid SMILES.*selected"):
        curate_dataframe(source)
