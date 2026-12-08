"""
SAM-assisted semi-automatic 3-class pediatric panoramic labeler for Dental_008#5.

Classes:
  0: permanent_erupted (erupted permanent tooth)
  1: deciduous (primary / deciduous tooth)
  2: tooth_germ (unerupted permanent tooth germ inside alveolar bone)

Usage:
  1) Pre-label seed images with existing Dental_008 YOLOv8m-seg weights:
     python scripts/sam_pediatric_labeler.py --prelabel --images_dir <dir> --out_dir <dir> --limit 20
  2) Interactive point-click SAM labeling (OpenCV GUI) on pre-labeled seed images:
     python scripts/sam_pediatric_labeler.py --annotate --images_dir <dir> --out_dir <dir>
"""

import argparse
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np

CLASS_NAMES = {
    0: "permanent_erupted",
    1: "deciduous",
    2: "tooth_germ",
}

CLASS_COLORS_BGR = {
    0: (80, 220, 80),    # green
    1: (0, 215, 255),    # yellow-orange
    2: (255, 100, 220),  # magenta
}


def polygon_to_yolo_seg_line(class_id: int, polygon_xy: list[list[float]], width: int, height: int) -> str:
    """Convert absolute pixel polygon [[x, y], ...] into a single YOLO-seg label line."""
    coords = []
    for x, y in polygon_xy:
        nx = max(0.0, min(1.0, float(x) / float(width)))
        ny = max(0.0, min(1.0, float(y) / float(height)))
        coords.append(f"{nx:.6f} {ny:.6f}")
    return f"{int(class_id)} " + " ".join(coords)


def export_annotations_to_yolo_seg(annotations: list[dict], width: int, height: int) -> list[str]:
    lines = []
    for ann in annotations:
        poly = ann.get("polygon", [])
        if len(poly) < 3:
            continue
        lines.append(polygon_to_yolo_seg_line(ann["class_id"], poly, width, height))
    return lines


def run_prelabel(images_dir: Path, out_dir: Path, weights_path: Path, limit: int = 20, conf: float = 0.25):
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = out_dir / "labels_yolo"
    labels_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    img_paths = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )[:limit]

    summary = []
    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        res = model.predict(str(img_path), conf=conf, verbose=False)[0]
        anns = []
        if res.masks is not None and res.masks.xy is not None:
            for idx, poly in enumerate(res.masks.xy):
                if len(poly) < 3:
                    continue
                score = float(res.boxes.conf[idx].item()) if res.boxes is not None else 1.0
                anns.append(
                    {
                        "class_id": 0,  # default to permanent_erupted; clinician re-tags deciduous/germ
                        "class_name": CLASS_NAMES[0],
                        "confidence": round(score, 4),
                        "source": "dental_008_prelabel",
                        "polygon": [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in poly],
                    }
                )
        payload = {
            "image": img_path.name,
            "width": w,
            "height": h,
            "verified": False,
            "annotations": anns,
        }
        (out_dir / f"{img_path.stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        yolo_lines = export_annotations_to_yolo_seg(anns, w, h)
        (labels_dir / f"{img_path.stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
        summary.append({"image": img_path.name, "prelabeled_teeth": len(anns)})

    (out_dir / "prelabel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Pre-labeled {len(summary)} pediatric seed images -> {out_dir}")


def retag_polygon_at_point(annotations: list[dict], x: float, y: float, new_class_id: int) -> bool:
    """Retag the topmost polygon containing (x, y) to new_class_id. Returns True if updated."""
    for i in range(len(annotations) - 1, -1, -1):
        poly = annotations[i].get("polygon", [])
        if len(poly) < 3:
            continue
        pts = np.array(poly, dtype=np.int32)
        if cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0:
            annotations[i]["class_id"] = int(new_class_id)
            annotations[i]["class_name"] = CLASS_NAMES[int(new_class_id)]
            annotations[i]["source"] = "clinician_retagged"
            return True
    return False


def run_interactive_annotate(images_dir: Path, out_dir: Path, sam_weights: Path):
    """
    OpenCV point-click SAM annotator:
      - Keys '0', '1', '2': switch active class (0=permanent_erupted, 1=deciduous, 2=tooth_germ)
      - Left click: add SAM positive point and extract polygon for active class
      - Shift + Left click or Middle click: retag existing polygon under cursor to active class
      - Right click: remove nearest polygon containing click point
      - Key 's': save JSON + YOLO-seg .txt and move to next image
      - Key 'q' or ESC: quit
    """
    from ultralytics import SAM

    sam_model = SAM(str(sam_weights))
    labels_dir = out_dir / "labels_yolo"
    labels_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(p for p in out_dir.glob("*.json") if p.name != "prelabel_summary.json")
    if not json_files:
        print(f"No pre-label JSON files found in {out_dir}. Run --prelabel first.")
        return

    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        img_path = images_dir / data["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        anns = data.get("annotations", [])
        active_cls = 2  # default to tooth_germ for adding missing germs

        def render():
            vis = img.copy()
            c_perm = sum(1 for a in anns if a["class_id"] == 0)
            c_decid = sum(1 for a in anns if a["class_id"] == 1)
            c_germ = sum(1 for a in anns if a["class_id"] == 2)
            for a in anns:
                pts = np.array(a["polygon"], dtype=np.int32)
                color = CLASS_COLORS_BGR.get(a["class_id"], (200, 200, 200))
                cv2.polylines(vis, [pts], True, color, 2)
            banner = (
                f"{data['image']} | Cls[{active_cls}:{CLASS_NAMES[active_cls]}] "
                f"(P:{c_perm} D:{c_decid} G:{c_germ}) | 0/1/2:Cls | LClick:SAM | Shift+L/MClick:Retag | RClick:Del | s:Save"
            )
            cv2.putText(vis, banner, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
            return vis

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_MBUTTONDOWN or (
                event == cv2.EVENT_LBUTTONDOWN and (flags & cv2.EVENT_FLAG_SHIFTKEY)
            ):
                retag_polygon_at_point(anns, x, y, active_cls)
            elif event == cv2.EVENT_LBUTTONDOWN:
                res = sam_model.predict(img, points=[[x, y]], labels=[1], verbose=False)[0]
                if res.masks is not None and res.masks.xy is not None and len(res.masks.xy) > 0:
                    poly = res.masks.xy[0]
                    if len(poly) >= 3:
                        anns.append(
                            {
                                "class_id": active_cls,
                                "class_name": CLASS_NAMES[active_cls],
                                "confidence": 1.0,
                                "source": "sam_clinician_click",
                                "polygon": [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in poly],
                            }
                        )
            elif event == cv2.EVENT_RBUTTONDOWN:
                for i in range(len(anns) - 1, -1, -1):
                    pts = np.array(anns[i]["polygon"], dtype=np.int32)
                    if cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0:
                        anns.pop(i)
                        break

        win_name = "Dental_008 Pediatric SAM Labeler"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win_name, on_mouse)

        quit_all = False
        while True:
            cv2.imshow(win_name, render())
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("0"), ord("1"), ord("2")):
                active_cls = int(chr(key))
            elif key == ord("s"):
                data["annotations"] = anns
                data["verified"] = True
                jf.write_text(json.dumps(data, indent=2), encoding="utf-8")
                yolo_lines = export_annotations_to_yolo_seg(anns, w, h)
                (labels_dir / f"{jf.stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
                print(f"Saved verified labels for {data['image']} ({len(anns)} instances)")
                break
            elif key in (ord("q"), 27):
                quit_all = True
                break

        cv2.destroyAllWindows()
        if quit_all:
            break


def main():
    parser = argparse.ArgumentParser(description="SAM-assisted 3-class pediatric tooth labeler (Dental_008#5)")
    parser.add_argument("--prelabel", action="store_true", help="Run initial Dental_008 pre-labeling")
    parser.add_argument("--annotate", action="store_true", help="Launch OpenCV SAM click annotator")
    parser.add_argument("--images_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "weights" / "best.pt")
    parser.add_argument("--sam_weights", type=Path, default=Path("sam_b.pt"))
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    if args.prelabel:
        run_prelabel(args.images_dir, args.out_dir, args.weights, limit=args.limit)
    elif args.annotate:
        run_interactive_annotate(args.images_dir, args.out_dir, args.sam_weights)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
