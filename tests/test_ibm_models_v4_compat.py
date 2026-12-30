import subprocess
import sys
import textwrap
from typing import Dict, Optional

from docling_core.types.doc.labels import DocItemLabel

from docling_eval.evaluators.pixel_layout_evaluator import PixelLayoutEvaluator


def _run_isolated(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_pixel_layout_evaluator_imports_without_ibm_models_layoutmodel():
    result = _run_isolated(
        """
        import sys
        from docling_core.types.doc.labels import DocItemLabel

        sys.modules["docling_ibm_models.layoutmodel"] = None
        sys.modules["docling_ibm_models.layoutmodel.labels"] = None

        from docling_eval.evaluators.pixel_layout_evaluator import PixelLayoutEvaluator

        pixel = PixelLayoutEvaluator()
        label_to_id, id_to_name = pixel._build_matrix_categories()
        assert len(label_to_id) == 17
        assert len(id_to_name) == 18
        assert id_to_name[0] == "Background"
        assert label_to_id[DocItemLabel.CAPTION] == 1
        assert id_to_name[1] == DocItemLabel.CAPTION.value
        assert label_to_id[DocItemLabel.KEY_VALUE_REGION] == 17
        assert id_to_name[17] == DocItemLabel.KEY_VALUE_REGION.value
        """
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_pixel_layout_label_mapping_remaps_and_excludes():
    label_mapping: Dict[DocItemLabel, Optional[DocItemLabel]] = {
        DocItemLabel.CAPTION: DocItemLabel.TITLE,
        DocItemLabel.DOCUMENT_INDEX: None,
    }
    evaluator = PixelLayoutEvaluator(label_mapping=label_mapping)
    assert len(evaluator._matrix_doclabelitem_to_id) == 16
    assert len(evaluator._matrix_id_to_name) == 17
    assert (
        evaluator._matrix_doclabelitem_to_id[DocItemLabel.CAPTION]
        == evaluator._matrix_doclabelitem_to_id[DocItemLabel.TITLE]
    )
    assert DocItemLabel.DOCUMENT_INDEX not in evaluator._matrix_doclabelitem_to_id
    assert DocItemLabel.CAPTION.value not in evaluator._matrix_id_to_name.values()


def test_readingorder_prefers_docling_postprocessing_import():
    result = _run_isolated(
        """
        import sys
        import types

        sys.modules["docling_ibm_models.reading_order"] = None
        sys.modules["docling_ibm_models.reading_order.reading_order_rb"] = None

        fake_mod = types.ModuleType("docling.models.postprocessing.reading_order_rb")

        class DoclingPageElement:
            pass

        class DoclingPredictor:
            pass

        fake_mod.PageElement = DoclingPageElement
        fake_mod.ReadingOrderPredictor = DoclingPredictor
        sys.modules["docling.models.postprocessing.reading_order_rb"] = fake_mod

        import docling_eval.evaluators.readingorder_evaluator as ro_mod

        assert ro_mod.ReadingOrderPageElement is DoclingPageElement
        assert isinstance(ro_mod.ReadingOrderEvaluator().ro_model, DoclingPredictor)
        """
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_readingorder_falls_back_to_legacy_ibm_models_import():
    result = _run_isolated(
        """
        import sys
        import types

        sys.modules["docling.models.postprocessing.reading_order_rb"] = None

        legacy_pkg = types.ModuleType("docling_ibm_models.reading_order")
        legacy_mod = types.ModuleType("docling_ibm_models.reading_order.reading_order_rb")

        class LegacyPageElement:
            pass

        class LegacyPredictor:
            pass

        legacy_mod.PageElement = LegacyPageElement
        legacy_mod.ReadingOrderPredictor = LegacyPredictor
        sys.modules["docling_ibm_models.reading_order"] = legacy_pkg
        sys.modules["docling_ibm_models.reading_order.reading_order_rb"] = legacy_mod

        import docling_eval.evaluators.readingorder_evaluator as ro_mod

        assert ro_mod.ReadingOrderPageElement is LegacyPageElement
        assert isinstance(ro_mod.ReadingOrderEvaluator().ro_model, LegacyPredictor)
        """
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
