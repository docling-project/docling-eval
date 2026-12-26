# SPDX-License-Identifier: MIT
"""Regression tests for independent table structure and content scores."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from docling.datamodel.base_models import ConversionStatus
from docling_core.types.doc.document import DoclingDocument, TableCell, TableData

from docling_eval.datamodels.dataset_record import DatasetRecordWithPrediction
from docling_eval.datamodels.types import EvaluationModality
from docling_eval.evaluators.base_evaluator import EvaluationRejectionType
from docling_eval.evaluators.table_evaluator import TableEvaluator


def _invoice(amount: str, *, merged: bool = False) -> DoclingDocument:
    doc = DoclingDocument(name="invoice")
    values = [f"Amount {amount}"] if merged else ["Amount", amount]
    cells = [
        TableCell(
            text=value,
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=i,
            end_col_offset_idx=i + (2 if merged else 1),
            col_span=2 if merged else 1,
        )
        for i, value in enumerate(values)
    ]
    doc.add_table(data=TableData(num_rows=1, num_cols=2, table_cells=cells))
    return doc


def _write_samples(root: Path, predictions: list[DoclingDocument]) -> None:
    rows = [
        DatasetRecordWithPrediction(
            doc_id=f"invoice_{idx}",
            status=ConversionStatus.SUCCESS,
            ground_truth_doc=_invoice("120"),
            predicted_doc=prediction,
            modalities=[EvaluationModality.TABLE_STRUCTURE],
        ).as_record_dict()
        for idx, prediction in enumerate(predictions)
    ]
    table = pa.Table.from_pylist(
        rows, schema=DatasetRecordWithPrediction.pyarrow_schema()
    )
    (root / "test").mkdir()
    pq.write_table(table, root / "test" / "part-0.parquet")


def test_content_changes_do_not_reduce_structure_score(tmp_path: Path) -> None:
    _write_samples(tmp_path, [_invoice("999")])
    result = TableEvaluator(concurrency=1)(ds_path=tmp_path, split="test")
    assert result.evaluated_samples == 1
    assert result.TEDS.total == 1
    assert result.TEDS.mean == pytest.approx(0.75)
    assert result.TEDS_struct.mean == pytest.approx(1.0)
    assert result.TEDS_struct.total == 1
    assert all(e.structure_only_evaluation for e in result.table_structure_evaluations)
    assert all(not e.structure_only_evaluation for e in result.evaluations)


@pytest.mark.parametrize("structure_only", [False, True])
def test_count_successful_tables(tmp_path: Path, structure_only: bool) -> None:
    _write_samples(tmp_path, [_invoice("120"), DoclingDocument(name="missing_table")])
    report = TableEvaluator(structure_only=structure_only, concurrency=1)(
        tmp_path, "test"
    )
    assert report.TEDS_struct.total == 1
    assert report.TEDS.total == (0 if structure_only else 1)
    assert report.evaluated_samples == 1
    assert report.rejected_samples[EvaluationRejectionType.MISMATHCED_DOCUMENT] == 1


def test_modes_agree_on_each_structure_score(tmp_path: Path) -> None:
    _write_samples(tmp_path, [_invoice("999"), _invoice("120", merged=True)])
    mixed = TableEvaluator(concurrency=2)(tmp_path, "test")
    structure = TableEvaluator(structure_only=True, concurrency=1)(tmp_path, "test")
    assert mixed.TEDS_struct.total == structure.TEDS_struct.total == 2
    expected = {
        (e.filename, e.table_id): e.TEDS for e in structure.table_structure_evaluations
    }
    assert expected[("invoice_0", 0)] == 1.0
    assert expected[("invoice_1", 0)] < 1.0
    assert {
        (e.filename, e.table_id): e.TEDS for e in mixed.table_structure_evaluations
    } == expected
