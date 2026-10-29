"""
Copyright (C) Iktos - All Rights Reserved
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from covalent_processing_boltz2.analysis.curate_affinity import (
    curate_csv,
    curate_dataframe,
)


def _source_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "record_id": [1, 2, 3, 4],
            "Target": ["P0DTD1", "P0DTD1", "OTHER", "P0DTD1"],
            "Site": ["CYS-145", "OTHER", "CYS-145", "cys-145"],
            "Value": [10.0, 20.0, 30.0, 40.0],
        }
    )


def test_curate_dataframe_keeps_only_exact_target_and_site_matches() -> None:
    source = _source_dataframe()

    result = curate_dataframe(source)

    assert result.to_dict(orient="records") == [source.iloc[0].to_dict()]
    assert list(result.columns) == list(source.columns)
    assert result.index.tolist() == [0]


@pytest.mark.parametrize("missing_column", ["Target", "Site"])
def test_curate_dataframe_requires_filter_columns(missing_column: str) -> None:
    source = _source_dataframe().drop(columns=missing_column)

    with pytest.raises(ValueError, match=missing_column):
        curate_dataframe(source)


def test_curate_csv_writes_filtered_records(tmp_path: Path) -> None:
    input_csv = tmp_path / "raw.csv"
    output_csv = tmp_path / "analysis" / "filtered.csv"
    _source_dataframe().to_csv(input_csv, index=False)

    records_written = curate_csv(input_csv, output_csv, expected_records=1)

    assert records_written == 1
    assert pd.read_csv(output_csv).to_dict(orient="records") == [
        _source_dataframe().iloc[0].to_dict()
    ]


def test_curate_csv_preserves_text_that_looks_like_missing_data(
    tmp_path: Path,
) -> None:
    input_csv = tmp_path / "raw.csv"
    output_csv = tmp_path / "filtered.csv"
    source = pd.DataFrame(
        {
            "Target": ["P0DTD1"],
            "Site": ["CYS-145"],
            "identifier": ["0007"],
            "annotation": ["NA"],
        }
    )
    source.to_csv(input_csv, index=False)

    curate_csv(input_csv, output_csv, expected_records=1)

    result = pd.read_csv(output_csv, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(result, source)


def test_curate_csv_rejects_unexpected_record_count(tmp_path: Path) -> None:
    input_csv = tmp_path / "raw.csv"
    output_csv = tmp_path / "filtered.csv"
    _source_dataframe().to_csv(input_csv, index=False)

    with pytest.raises(ValueError, match="expected 553, found 1"):
        curate_csv(input_csv, output_csv)

    assert not output_csv.exists()
