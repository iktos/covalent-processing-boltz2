"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from covalent_processing_boltz2.biscovalent.export_yaml import (
    BOND1_PROTEIN_ATOM,
    BOND2_PROTEIN_ATOM,
    SEQUENCE,
    export_yaml_files,
)


def _reaction_products() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": ["CIS02993"],
            "smiles_after_reaction": ["C[C:1][C:2]O"],
            "atom_id_1": ["C60"],
            "atom_id_2": ["C61"],
            "error": [""],
        }
    )


def test_export_yaml_files_writes_bis_covalent_fixed_format(tmp_path: Path) -> None:
    output_dir = tmp_path / "biscovalent"

    paths = export_yaml_files(_reaction_products(), output_dir)

    assert paths == [output_dir / "CIS02993.yaml"]
    content = paths[0].read_text(encoding="utf-8")
    assert f"sequence: {SEQUENCE}" in content
    assert "smiles: 'C[C:1][C:2]O'" in content
    assert f"atom1: {BOND1_PROTEIN_ATOM}" in content
    assert "atom2: [B, 1, C60]" in content
    assert f"atom1: {BOND2_PROTEIN_ATOM}" in content
    assert "atom2: [B, 1, C61]" in content
    assert content.endswith("      binder: B\n")


def test_export_yaml_files_rejects_upstream_error(tmp_path: Path) -> None:
    source = _reaction_products()
    source.loc[0, "error"] = "reaction failed"

    with pytest.raises(ValueError, match="reaction failed"):
        export_yaml_files(source, tmp_path / "biscovalent")


def test_export_yaml_files_rejects_missing_atom_id(tmp_path: Path) -> None:
    source = _reaction_products()
    source.loc[0, "atom_id_2"] = None

    with pytest.raises(ValueError, match="atom_id_2"):
        export_yaml_files(source, tmp_path / "biscovalent")


def test_export_yaml_files_rejects_duplicate_ids(tmp_path: Path) -> None:
    source = pd.concat([_reaction_products(), _reaction_products()], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate IDs"):
        export_yaml_files(source, tmp_path / "biscovalent")
