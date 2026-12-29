import argparse
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

from dental_core import (
    DECIDUOUS_FDI,
    DECIDUOUS_TO_PERMANENT_FDI,
    DENTITION_CLASS_NAMES,
    DENTITION_CLASS_TO_ID,
    PERMANENT_FDI,
    SUPERNUMERARY_FDI,
    PanoramaHiTLDocument,
    PanoramaImageMeta,
    ToothAnnotation,
    load_panorama_normalized,
)
from numbering.arch_sequence_matcher import assign_dual_row_fdi_labels, assign_fdi_labels
from numbering.fdi_corrector import correct_fdi_numbers

FDI_32_SORTED: List[int] = sorted(PERMANENT_FDI)
FDI_TO_YOLO_CLS32: Dict[int, int] = {fdi: idx for idx, fdi in enumerate(FDI_32_SORTED)}


def resolve_default_008_weights(module_root: Optional[Union[str, Path]] = None) -> Optional[Path]:
    root = Path(module_root) if module_root else Path(__file__).resolve().parents[2]
    candidates = [
        root / "models" / "yolov8m_best.pt",
        root / "weights" / "yolov8m_best.pt",
        root / "weights" / "best.pt",
        root / "models" / "yolov8m_best.onnx",
        root / "weights" / "yolov8m_best.onnx",
    ]
    for p in candidates:
        if p.is_file() and p.stat().st_size > 1024:
            return p
    return None


def mask_to_polygon_px(
    mask_bool: np.ndarray,
    fallback_bbox: Sequence[float],
    epsilon_ratio: float = 0.006,
) -> List[List[float]]:
    """Extract simplified exterior polygon [[x, y], ...] from a binary tooth mask."""
    mask_u8 = (mask_bool.astype(np.uint8)) * 255
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        largest = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(largest) >= 9.0:
            peri = cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, max(1.0, epsilon_ratio * peri), True)
            pts = approx.reshape(-1, 2)
            if len(pts) >= 3:
                return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts]
    x1, y1, x2, y2 = map(float, fallback_bbox[:4])
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def build_seed_document_from_detections(
    image_meta: PanoramaImageMeta,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    masks_bool: Optional[np.ndarray] = None,
    raw_yolo_fdi: Optional[np.ndarray] = None,
    class_ids: Optional[np.ndarray] = None,
    conf_threshold: float = 0.20,
    source_model: str = "Dental_008-YOLOv8m-seg",
) -> PanoramaHiTLDocument:
    """
    Convert raw tooth segmentation detections into a Dental_Core PanoramaHiTLDocument
    with 2-stage DP FDI assignment, uncertainty flags, supernumerary (#19/#29/#39/#49)
    separation, and optional 3-class pediatric dual-row FDI mapping (0=permanent_erupted,
    1=deciduous, 2=tooth_germ).
    """
    w, h = image_meta.width, image_meta.height
    if len(boxes_xyxy) == 0:
        return PanoramaHiTLDocument(
            image_meta=image_meta,
            teeth=[],
            hitl_status="seed",
            source_model=source_model,
        )

    boxes_t = torch.as_tensor(boxes_xyxy, dtype=torch.float32)
    scores_t = torch.as_tensor(scores, dtype=torch.float32)
    boxes_np = np.asarray(boxes_xyxy, dtype=np.float32)
    scores_np = np.asarray(scores, dtype=np.float32)

    use_3cls = class_ids is not None and len(class_ids) == len(boxes_xyxy)
    cls_np = np.asarray(class_ids, dtype=int) if use_3cls else np.zeros(len(boxes_xyxy), dtype=int)

    if use_3cls:
        assigned_fdi_t, dual_unc_t = assign_dual_row_fdi_labels(boxes_t, scores_t, cls_np, w, h)
        labels_np = assigned_fdi_t.cpu().numpy().astype(int)
        unc_np = dual_unc_t.cpu().numpy().astype(bool)
    else:
        if raw_yolo_fdi is not None and len(raw_yolo_fdi) == len(boxes_xyxy):
            seed_fdi_t = torch.as_tensor(raw_yolo_fdi, dtype=torch.int64)
        else:
            seed_fdi_t = assign_fdi_labels(boxes_t, scores_t, w, h)

        corrected_fdi, unc_flags = correct_fdi_numbers(boxes_t, seed_fdi_t, return_uncertainty=True)
        labels_np = corrected_fdi.cpu().numpy().astype(int) if hasattr(corrected_fdi, "cpu") else np.asarray(corrected_fdi, dtype=int)
        unc_np = unc_flags.cpu().numpy().astype(bool) if hasattr(unc_flags, "cpu") else np.asarray(unc_flags, dtype=bool)

    is_super = np.zeros(len(boxes_np), dtype=bool)
    centers_y = 0.5 * (boxes_np[:, 1] + boxes_np[:, 3])
    sorted_y = np.sort(centers_y)
    if len(sorted_y) > 1:
        gaps = np.diff(sorted_y)
        idx_gap = int(np.argmax(gaps))
        split_y = float(0.5 * (sorted_y[idx_gap] + sorted_y[idx_gap + 1]))
    else:
        split_y = float(np.median(centers_y))
    center_x = w / 2.0

    for i in range(len(boxes_np)):
        if labels_np[i] == 0 and scores_np[i] >= conf_threshold:
            bx1, by1, bx2, by2 = boxes_np[i]
            bcx = 0.5 * (bx1 + bx2)
            bcy = 0.5 * (by1 + by2)
            is_upper = bcy < split_y
            is_right_patient = bcx <= center_x
            labels_np[i] = (19 if is_right_patient else 29) if is_upper else (49 if is_right_patient else 39)
            is_super[i] = True

    anterior_cx = [
        0.5 * (boxes_np[i, 0] + boxes_np[i, 2])
        for i in range(len(boxes_np))
        if int(labels_np[i]) in {11, 21, 31, 41}
    ]
    image_meta.midline_x = round(float(np.mean(anterior_cx)), 2) if anterior_cx else round(w / 2.0, 2)

    teeth: List[ToothAnnotation] = []
    for i in range(len(boxes_np)):
        fdi_val = int(labels_np[i])
        if fdi_val <= 0 or float(scores_np[i]) < conf_threshold:
            continue
        bbox_list = [round(float(c), 2) for c in boxes_np[i, :4]]
        if masks_bool is not None and i < len(masks_bool):
            poly = mask_to_polygon_px(masks_bool[i], bbox_list)
        else:
            poly = []
        cls_id = int(cls_np[i]) if 0 <= int(cls_np[i]) < len(DENTITION_CLASS_NAMES) else 0
        cls_name = DENTITION_CLASS_NAMES[cls_id]
        if fdi_val in DECIDUOUS_FDI and cls_id == 0:
            cls_name = "deciduous"
            cls_id = DENTITION_CLASS_TO_ID[cls_name]
        teeth.append(
            ToothAnnotation(
                fdi=fdi_val,
                bbox_xyxy=bbox_list,
                polygon_px=poly,
                confidence=round(float(scores_np[i]), 4),
                uncertain=bool(unc_np[i]),
                is_supernumerary=bool(is_super[i] or fdi_val in SUPERNUMERARY_FDI),
                tooth_class=cls_name,
                tooth_class_id=cls_id,
                is_tooth_germ=bool(cls_name == "tooth_germ"),
            )
        )

    detected_perm = {t.fdi for t in teeth if t.fdi in PERMANENT_FDI}
    decid_successors = {DECIDUOUS_TO_PERMANENT_FDI[t.fdi] for t in teeth if t.fdi in DECIDUOUS_TO_PERMANENT_FDI}
    germ_fdis = {t.fdi for t in teeth if t.is_tooth_germ and t.fdi in PERMANENT_FDI}
    covered_perm = detected_perm | decid_successors | germ_fdis
    # Exclude third molars (18, 28, 38, 48) and teeth covered by deciduous/germ precursors
    missing_seed = sorted(f for f in PERMANENT_FDI if f not in covered_perm and (f % 10) != 8)

    return PanoramaHiTLDocument(
        image_meta=image_meta,
        teeth=teeth,
        missing_fdi=missing_seed,
        hitl_status="seed",
        source_model=source_model,
    )


def predict_panorama_hitl_seed(
    source: Union[str, os.PathLike, bytes],
    model_path: Optional[Union[str, os.PathLike]] = None,
    conf_threshold: float = 0.20,
    iou_threshold: float = 0.50,
    custom_detector: Optional[Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]] = None,
) -> PanoramaHiTLDocument:
    """
    Run initial Dental_008 tooth instance segmentation + FDI numbering on a panorama
    and return a canonical Dental_Core PanoramaHiTLDocument ready for Dental_015 HiTL review.
    """
    bgr_img, image_meta = load_panorama_normalized(source)
    h, w = bgr_img.shape[:2]

    if custom_detector is not None:
        boxes_np, scores_np, masks_np = custom_detector(bgr_img)
        return build_seed_document_from_detections(
            image_meta=image_meta,
            boxes_xyxy=boxes_np,
            scores=scores_np,
            masks_bool=masks_np,
            conf_threshold=conf_threshold,
            source_model="Dental_008-CustomDetector",
        )

    resolved = Path(model_path) if model_path else resolve_default_008_weights()
    if resolved is None or not resolved.exists():
        raise FileNotFoundError(
            "Dental_008 model weights not found. Place yolov8m_best.pt in models/ or weights/, or pass model_path."
        )

    from ultralytics import YOLO

    yolo = YOLO(str(resolved))
    res = yolo(bgr_img, verbose=False, conf=conf_threshold, iou=iou_threshold)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return build_seed_document_from_detections(
            image_meta=image_meta,
            boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
            scores=np.zeros((0,), dtype=np.float32),
            conf_threshold=conf_threshold,
            source_model=f"Dental_008-{resolved.name}",
        )

    boxes_np = res.boxes.xyxy.cpu().numpy().astype(np.float32)
    scores_np = res.boxes.conf.cpu().numpy().astype(np.float32)
    class_ids_np: Optional[np.ndarray] = None
    names_map = getattr(yolo, "names", {}) or {}
    if len(names_map) == 3 and hasattr(res.boxes, "cls") and res.boxes.cls is not None:
        class_ids_np = res.boxes.cls.cpu().numpy().astype(int)
    masks_bool: Optional[np.ndarray] = None
    if res.masks is not None:
        resized = torch.nn.functional.interpolate(
            res.masks.data.float().unsqueeze(1),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        masks_bool = (resized.cpu().numpy() > 0.5)

    return build_seed_document_from_detections(
        image_meta=image_meta,
        boxes_xyxy=boxes_np,
        scores=scores_np,
        masks_bool=masks_bool,
        class_ids=class_ids_np,
        conf_threshold=conf_threshold,
        source_model=f"Dental_008-{resolved.name}",
    )


def extract_tooth_crops(
    image_bgr: np.ndarray,
    doc: PanoramaHiTLDocument,
    margin_ratio: float = 0.25,
) -> List[Dict[str, Any]]:
    """
    Extract padded individual tooth ROI crops and local masks from a PanoramaHiTLDocument
    for downstream P1/P2 modules (Dental_013 restoration classification, Dental_002 caries patch detection).
    """
    h, w = image_bgr.shape[:2]
    crops: List[Dict[str, Any]] = []
    for tooth in doc.teeth:
        x1, y1, x2, y2 = tooth.bbox_xyxy
        tw = max(4.0, x2 - x1)
        th = max(4.0, y2 - y1)
        px1 = max(0, int(round(x1 - tw * margin_ratio)))
        py1 = max(0, int(round(y1 - th * margin_ratio)))
        px2 = min(w, int(round(x2 + tw * margin_ratio)))
        py2 = min(h, int(round(y2 + th * margin_ratio)))
        if px2 <= px1 or py2 <= py1:
            continue

        crop_bgr = image_bgr[py1:py2, px1:px2].copy()
        local_mask = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        poly = tooth.ensure_polygon()
        shifted = np.array([[int(round(p[0])) - px1, int(round(p[1])) - py1] for p in poly], dtype=np.int32)
        cv2.fillPoly(local_mask, [shifted], 255)

        crops.append(
            {
                "instance_id": tooth.instance_id,
                "fdi": tooth.fdi,
                "is_supernumerary": tooth.is_supernumerary,
                "bbox_xyxy": list(tooth.bbox_xyxy),
                "crop_xyxy": [px1, py1, px2, py2],
                "crop_bgr": crop_bgr,
                "local_mask": local_mask,
                "confidence": tooth.confidence,
            }
        )
    return crops


def hitl_doc_to_yolo_lines(
    doc: PanoramaHiTLDocument,
    class_mode: str = "single_tooth",
) -> List[str]:
    """
    Convert a clinician-verified PanoramaHiTLDocument into YOLOv8-seg label lines:
    `<class_id> x1 y1 x2 y2 ... xn yn` (normalized to [0, 1]).
    - class_mode='single_tooth': class 0 = Tooth (matches 1-class agnostic YOLOv8m-seg + DP architecture).
    - class_mode='fdi_32': classes 0..31 mapped to permanent FDI_32_SORTED.
    """
    w, h = float(doc.image_meta.width), float(doc.image_meta.height)
    lines: List[str] = []
    for tooth in doc.teeth:
        if class_mode == "single_tooth":
            cls_id = 0
        elif class_mode == "pediatric_3cls":
            if tooth.is_tooth_germ or tooth.tooth_class == "tooth_germ":
                cls_id = 2
            elif tooth.fdi in DECIDUOUS_FDI or tooth.tooth_class == "deciduous":
                cls_id = 1
            else:
                cls_id = 0
        elif class_mode == "fdi_32":
            if tooth.fdi not in FDI_TO_YOLO_CLS32:
                continue
            cls_id = FDI_TO_YOLO_CLS32[tooth.fdi]
        else:
            raise ValueError(f"Unsupported class_mode: {class_mode}")

        poly = tooth.ensure_polygon()
        if len(poly) < 3:
            continue
        coords_norm: List[str] = []
        for px, py in poly:
            nx = max(0.0, min(1.0, float(px) / w))
            ny = max(0.0, min(1.0, float(py) / h))
            coords_norm.append(f"{nx:.6f}")
            coords_norm.append(f"{ny:.6f}")
        lines.append(f"{cls_id} " + " ".join(coords_norm))
    return lines


def export_hitl_golden_to_yolo_seg(
    golden_json_paths: Sequence[Union[str, Path]],
    output_dir: Union[str, Path],
    class_mode: str = "single_tooth",
    only_verified: bool = True,
) -> Dict[str, Any]:
    """
    Batch-export clinician-verified Golden HiTL JSON files into a YOLOv8-seg retraining dataset structure:
    output_dir/
      labels/train/<stem>.txt
      data.yaml
    """
    out_root = Path(output_dir)
    labels_dir = out_root / "labels" / "train"
    labels_dir.mkdir(parents=True, exist_ok=True)

    exported_files = 0
    exported_teeth = 0

    for jpath in golden_json_paths:
        doc = PanoramaHiTLDocument.load_json(jpath)
        if only_verified and doc.hitl_status != "verified_golden":
            continue
        lines = hitl_doc_to_yolo_lines(doc, class_mode=class_mode)
        stem = Path(doc.image_meta.filename).stem or Path(jpath).stem
        (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        exported_files += 1
        exported_teeth += len(lines)

    if class_mode == "single_tooth":
        names_yaml = "  0: tooth\n"
    elif class_mode == "pediatric_3cls":
        names_yaml = "  0: permanent_erupted\n  1: deciduous\n  2: tooth_germ\n"
    else:
        names_yaml = "".join(f"  {idx}: FDI_{fdi}\n" for idx, fdi in enumerate(FDI_32_SORTED))

    yaml_text = (
        f"path: {out_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        f"{names_yaml}"
    )
    (out_root / "data.yaml").write_text(yaml_text, encoding="utf-8")
    return {
        "exported_documents": exported_files,
        "exported_teeth": exported_teeth,
        "labels_dir": str(labels_dir),
        "data_yaml": str(out_root / "data.yaml"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dental_008 HiTL Seed Inference & Retraining Exporter")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_infer = sub.add_parser("infer", help="Generate HiTL seed JSON for a single panorama")
    p_infer.add_argument("--image", required=True, help="Input panorama path (DICOM/PNG/JPG)")
    p_infer.add_argument("--out", required=True, help="Output seed JSON path")
    p_infer.add_argument("--weights", default=None, help="Optional YOLOv8-seg weights path")
    p_infer.add_argument("--conf", type=float, default=0.20)

    p_exp = sub.add_parser("export-yolo", help="Export verified HiTL Golden JSONs to YOLOv8-seg format")
    p_exp.add_argument("--golden-dir", required=True, help="Directory containing *.json Golden HiTL files")
    p_exp.add_argument("--out-dir", required=True, help="Output YOLO dataset directory")
    p_exp.add_argument("--class-mode", choices=["single_tooth", "pediatric_3cls", "fdi_32"], default="single_tooth")

    args = parser.parse_args()
    if args.cmd == "infer":
        doc = predict_panorama_hitl_seed(args.image, model_path=args.weights, conf_threshold=args.conf)
        saved = doc.save_json(args.out)
        print(f"Saved Dental_008 HiTL seed JSON ({len(doc.teeth)} teeth) -> {saved}")
    elif args.cmd == "export-yolo":
        jsons = sorted(Path(args.golden_dir).glob("*.json"))
        summary = export_hitl_golden_to_yolo_seg(jsons, args.out_dir, class_mode=args.class_mode)
        print(f"Exported YOLO-seg labels: {summary}")


if __name__ == "__main__":
    main()
