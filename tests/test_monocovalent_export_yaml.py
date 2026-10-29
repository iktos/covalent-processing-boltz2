"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from covalent_processing_boltz2.monocovalent.export_yaml import (
    MSA_PATH,
    SEQUENCE,
    export_yaml_files,
)


def _reaction_products(row_count: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "smiles_after_reaction": [
                f"C[C:{index + 1}]" for index in range(row_count)
            ],
            "atom_id": [f"C{index + 1}" for index in range(row_count)],
            "ID": [f"CIS{index + 1:05d}" for index in range(row_count)],
        }
    )


def test_export_yaml_files_writes_fixed_format_to_default_directory(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "monocovalent"

    paths = export_yaml_files(_reaction_products(), output_dir)

    assert paths == [output_dir / "CIS00001.yaml"]
    content = paths[0].read_text(encoding="utf-8")
    assert f"sequence: {SEQUENCE}" in content
    assert f"msa: {MSA_PATH}" in content
    assert "smiles: 'C[C:1]'" in content
    assert "atom1: [A, 145, SG]" in content
    assert "atom2: [B, 1, C1]" in content
    assert content.endswith("      binder: B\n")


def test_export_yaml_files_splits_rows_into_balanced_contiguous_batches(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "monocovalent"

    paths = export_yaml_files(_reaction_products(5), output_dir, batch_count=2)

    assert [path.parent.name for path in paths] == [
        "monocovalent_batch1",
        "monocovalent_batch1",
        "monocovalent_batch1",
        "monocovalent_batch2",
        "monocovalent_batch2",
    ]
    assert all(path.is_file() for path in paths)


@pytest.mark.parametrize("batch_count", [0, -1, 4])
def test_export_yaml_files_rejects_invalid_batch_count(
    tmp_path: Path, batch_count: int
) -> None:
    with pytest.raises(ValueError, match="Batch count"):
        export_yaml_files(_reaction_products(3), tmp_path / "monocovalent", batch_count)


def test_export_yaml_files_rejects_duplicate_ids(tmp_path: Path) -> None:
    source = _reaction_products(2)
    source.loc[1, "ID"] = source.loc[0, "ID"]

    with pytest.raises(ValueError, match="Duplicate IDs"):
        export_yaml_files(source, tmp_path / "monocovalent")
