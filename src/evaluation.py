from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
import os
Box = Tuple[float, float, float, float]  # (x1,y1,x2,y2)


@dataclass(frozen=True)
class Pred:
    image: str
    bbox: Box

def save_gt(folder_path:str):
    '''opens all sub folders of the folder and saves the gts inside them in json as a dictionary'''
    list_folders = os.listdir(folder_path)
    list_gt = []
    gt_dict = {}
    marker = ".jp2"
    for path in list_folders :
        for gt in os.listdir(folder_path +"/" + path):
            list_gt.append(gt)
    for gt in list_gt:
        i = gt.find(marker)
        img , coord = gt[:i+4] , gt[i+5:]
        coord = coord.split("_")
        coord = coord[1]
        coord = os.path.splitext(os.path.basename(coord))[0]
        coord = coord.split()
        coord = tuple(map(float , coord))
        if img in gt_dict :
            gt_dict[img].append(coord)
        else:
            gt_dict[img] = [coord]
    with open("data/gt.json" , mode = 'w') as f:
        json.dump(gt_dict , f)
    return
              
        
def load_gt(gt_path: str = "data/gt.json") -> Dict[str, List[Box]]:
    """
    Returns: mapping image_name -> list of GT boxes
    """
    with open(gt_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    gt = {}
    for img , items in raw.items():
        boxes: List[Box] = []
        for it in items:
            boxes.append((float(it[0]), float(it[1]), float(it[2]), float(it[3])))
        gt[img] = boxes
    return gt


def _area(b: Box) -> float:
    x1, y1, x2, y2 = b
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = _area(a) + _area(b) - inter
    if union <= 0:
        return 0.0
    return inter / union


def center_in_gt(pred: Box, gt: Box) -> bool:
    px1, py1, px2, py2 = gt
    cx = (px1 + px2) / 2.0
    cy = (py1 + py2) / 2.0
    gx1, gy1, gx2, gy2 = pred
    return (gx1 <= cx <= gx2) and (gy1 <= cy <= gy2)


def is_positive(
    pred_box: Box,
    gt_boxes: List[Box],
    mode: str = "center",
    iou_thresh: float = 0.3,
) -> bool:
    """
    Does NOT do 1-1 matching (just "is there any GT that matches?").
    Use match_predictions_to_gt() for proper evaluation.
    """
    if mode == "center":
        return any(center_in_gt(pred_box, g) for g in gt_boxes)
    elif mode == "iou":
        return any(iou(pred_box, g) >= iou_thresh for g in gt_boxes)
    else:
        raise ValueError(f"Unknown mode={mode}. Use 'center' or 'iou'.")


def match_predictions_to_gt(
    preds: List[Pred],
    gt_map: Dict[str, List[Box]],
    mode: str = "center",
    iou_thresh: float = 0.1,
) -> Tuple[np.ndarray, int]:
    """
    One-to-one matching per image.
    Returns:
      tp_flags: array of 0/1 for each prediction in *global score-sorted order*
      total_gt: total number of GT boxes across all images
    """
    # total GT count
    total_gt = sum(len(v) for v in gt_map.values())

    # track per-image which GT boxes have been matched
    matched = {img: [False] * len(gt_map.get(img, [])) for img in gt_map.keys()}

    tp_flags = np.zeros(len(preds), dtype=np.int32)

    for i, p in enumerate(preds):
        gt_boxes = gt_map.get(p.image, [])
        if len(gt_boxes) == 0:
            tp_flags[i] = 0
            continue

        # find the "best" unmatched GT for this prediction
        best_j: Optional[int] = None
        best_val = -1.0

        for j, g in enumerate(gt_boxes):
            # skip if already matched
            if matched.get(p.image, [])[j]:
                continue

            if mode == "center":
                ok = center_in_gt(p.bbox, g)
                val = 1.0 if ok else 0.0
            else:  # mode == "iou"
                val = iou(p.bbox, g)
                ok = val >= iou_thresh

            if ok and val > best_val:
                best_val = val
                best_j = j

        if best_j is not None:
            tp_flags[i] = 1
            matched[p.image][best_j] = True
        else:
            tp_flags[i] = 0

    return tp_flags, total_gt


def precision_recall_from_tp(tp_flags: np.ndarray, total_gt: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given tp_flags , compute PR arrays.
    """
    if total_gt == 0:
        # no GT: conventionally, recall is 0; precision can be defined as 0
        n = len(tp_flags)
        return np.zeros(n), np.zeros(n)

    tp_cum = np.cumsum(tp_flags)
    fp_cum = np.cumsum(1 - tp_flags)

    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    recall = tp_cum / total_gt
    return precision[-1], recall[-1]


def average_precision(precision: np.ndarray, recall: np.ndarray) -> float:
    """
    VOC-style AP with precision envelope (continuous integration).
    """
    # add boundary points
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    # precision envelope (monotonic decreasing)
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    # integrate area under curve
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


# ---------------------------
# Example usage
# ---------------------------
if __name__ == "__main__":
    gt_map = load_gt("gt.json")

    # example predictions
    preds = [
        Pred(image="img_0001.png", bbox=(30, 60, 62, 92), score=0.92),
        Pred(image="img_0001.png", bbox=(118, 78, 150, 110), score=0.80),
        Pred(image="img_0002.png", bbox=(10, 10, 42, 42), score=0.70),
    ]

    tp_flags, total_gt = match_predictions_to_gt(preds, gt_map, mode="center")
    prec, rec = precision_recall_from_tp(tp_flags, total_gt)
    ap = average_precision(prec, rec)

    print("Total GT:", total_gt)
    print("AP:", ap)
    if len(prec) > 0:
        print("Final Precision:", float(prec[-1]), "Final Recall:", float(rec[-1]))
