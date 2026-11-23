from pathlib import Path
import sys
import cv2
import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dental_core import SCHEMA_VERSION, PanoramaHiTLDocument
from dentex_seg.hitl_seed import (
    extract_tooth_crops,
    export_hitl_golden_to_yolo_seg,
    hitl_doc_to_yolo_lines,
    predict_panorama_hitl_seed,
)


def _mock_panorama_detector(bgr_img: np.ndarray):
    """Simulate 8 upper and 8 lower tooth detections + 1 maxillary supernumerary tooth."""
    h, w = bgr_img.shape[:2]
    boxes = []
    scores = []
    masks = []

    # Upper arch: 4 right (Q1: 14..11) + 4 left (Q2: 21..24) around y=220..380
    upper_xs = [680, 760, 840, 930, 1030, 1110, 1190, 1270]
    for cx in upper_xs:
        x1, y1, x2, y2 = cx - 30, 220, cx + 30, 380
        boxes.append([x1, y1, x2, y2])
        scores.append(0.93)
        m = np.zeros((h, w), dtype=bool)
        m[y1 + 5 : y2 - 5, x1 + 4 : x2 - 4] = True
        masks.append(m)

    # Lower arch: 4 right (Q4: 44..41) + 4 left (Q3: 31..34) around y=520..690
    lower_xs = [690, 770, 850, 935, 1025, 1105, 1185, 1265]
    for cx in lower_xs:
        x1, y1, x2, y2 = cx - 28, 520, cx + 28, 690
        boxes.append([x1, y1, x2, y2])
        scores.append(0.91)
        m = np.zeros((h, w), dtype=bool)
        m[y1 + 5 : y2 - 5, x1 + 4 : x2 - 4] = True
        masks.append(m)

    return np.asarray(boxes, dtype=np.float32), np.asarray(scores, dtype=np.float32), np.asarray(masks, dtype=bool)


def test_predict_panorama_hitl_seed_and_crops(tmp_path):
    pano = np.full((900, 2000, 3), 120, dtype=np.uint8)
    pano_path = tmp_path / "sample_pano.png"
    cv2.imwrite(str(pano_path), pano)

    seed_doc = predict_panorama_hitl_seed(pano_path, custom_detector=_mock_panorama_detector)
    assert seed_doc.schema_version == SCHEMA_VERSION
    assert seed_doc.hitl_status == "seed"
    assert seed_doc.image_meta.width == 2000
    assert seed_doc.image_meta.height == 900
    assert len(seed_doc.teeth) == 16

    fdi_set = {t.fdi for t in seed_doc.teeth}
    assert {11, 21, 31, 41}.issubset(fdi_set)
    for t in seed_doc.teeth:
        assert len(t.polygon_px) >= 4
        assert 0.0 < t.confidence <= 1.0

    # Test tooth crop extraction for downstream P1 (Dental_013 / Dental_002)
    crops = extract_tooth_crops(pano, seed_doc, margin_ratio=0.2)
    assert len(crops) == 16
    assert crops[0]["crop_bgr"].ndim == 3
    assert crops[0]["local_mask"].dtype == np.uint8
    assert int(np.max(crops[0]["local_mask"])) == 255


def test_export_hitl_golden_to_yolo_seg(tmp_path):
    pano = np.full((900, 2000, 3), 90, dtype=np.uint8)
    pano_path = tmp_path / "case_hitl_01.jpg"
    cv2.imwrite(str(pano_path), pano)

    doc = predict_panorama_hitl_seed(pano_path, custom_detector=_mock_panorama_detector)
    # Simulate clinician correction in Dental_015 and promote to verified_golden
    doc.teeth[0].clinician_corrected = True
    doc.hitl_status = "verified_golden"
    doc.annotator = "clinician_hc"

    golden_json = tmp_path / "golden" / "case_hitl_01.json"
    doc.save_json(golden_json)

    # Check both single_tooth and fdi_32 label serialization
    lines_single = hitl_doc_to_yolo_lines(doc, class_mode="single_tooth")
    assert len(lines_single) == 16
    assert lines_single[0].startswith("0 ")

    lines_fdi = hitl_doc_to_yolo_lines(doc, class_mode="fdi_32")
    assert len(lines_fdi) == 16

    yolo_out = tmp_path / "yolo_retrain"
    summary = export_hitl_golden_to_yolo_seg([golden_json], yolo_out, class_mode="single_tooth")
    assert summary["exported_documents"] == 1
    assert summary["exported_teeth"] == 16
    assert (yolo_out / "labels" / "train" / "case_hitl_01.txt").is_file()
    assert (yolo_out / "data.yaml").is_file()

    # Reload check
    reloaded = PanoramaHiTLDocument.load_json(golden_json)
    assert reloaded.hitl_status == "verified_golden"
    assert reloaded.teeth[0].clinician_corrected is True
