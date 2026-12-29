import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dental_core import PanoramaImageMeta
from dentex_seg.hitl_seed import build_seed_document_from_detections, hitl_doc_to_yolo_lines


def test_build_seed_document_3cls_dual_row_mapping():
    meta = PanoramaImageMeta(filename="pediatric_demo.png", width=1000, height=500)
    # Minimal mixed dentition:
    # - Permanent erupted: #16 (right upper), #11 (right upper central), #21 (left upper central), #26 (left upper)
    # - Deciduous: #55 (near #15 slot), #54 (near #14 slot)
    # - Tooth germ: directly superior to #55 -> successor permanent #15
    boxes = np.array(
        [
            [200, 180, 250, 240],  # perm upper right molar
            [450, 180, 490, 240],  # perm #11
            [510, 180, 550, 240],  # perm #21
            [750, 180, 800, 240],  # perm upper left molar
            [260, 190, 300, 240],  # deciduous #55 / #52 slot
            [310, 190, 350, 240],  # deciduous #54 / #51 slot
            [262, 110, 298, 165],  # tooth_germ aligned horizontally with [260..300]
        ],
        dtype=np.float32,
    )
    scores = np.array([0.95, 0.96, 0.94, 0.93, 0.90, 0.89, 0.88], dtype=np.float32)
    class_ids = np.array([0, 0, 0, 0, 1, 1, 2], dtype=int)

    doc = build_seed_document_from_detections(
        image_meta=meta,
        boxes_xyxy=boxes,
        scores=scores,
        class_ids=class_ids,
        conf_threshold=0.20,
        source_model="Dental_008-3cls-test",
    )

    assert len(doc.teeth) == 7
    classes_present = {t.tooth_class for t in doc.teeth}
    assert classes_present == {"permanent_erupted", "deciduous", "tooth_germ"}

    decid_teeth = [t for t in doc.teeth if t.tooth_class == "deciduous"]
    assert all(51 <= t.fdi <= 85 for t in decid_teeth)

    germ_teeth = [t for t in doc.teeth if t.tooth_class == "tooth_germ"]
    assert len(germ_teeth) == 1
    assert germ_teeth[0].is_tooth_germ is True
    assert germ_teeth[0].tooth_class_id == 2
    assert 11 <= germ_teeth[0].fdi <= 18
    # Successor germ FDI should NOT be flagged in missing_fdi
    assert germ_teeth[0].fdi not in doc.missing_fdi

    yolo_lines = hitl_doc_to_yolo_lines(doc, class_mode="pediatric_3cls")
    assert len(yolo_lines) == 7
    cls_set = {int(line.split()[0]) for line in yolo_lines}
    assert cls_set == {0, 1, 2}
