import numpy as np
import torch

def assign_fdi_labels(boxes, scores, image_width, image_height):
    """
    1-Stage 모델이 탐지한 치아 Bounding Box 좌표를 기반으로 
    위치와 간격을 계산하여 FDI 번호를 매핑하는 알고리즘.
    boxes: Tensor [N, 4] (x_min, y_min, x_max, y_max)
    scores: Tensor [N]
    """
    if len(boxes) == 0:
        return torch.zeros(0, dtype=torch.int64, device=boxes.device)
        
    boxes_np = boxes.cpu().numpy()
    centers_x = (boxes_np[:, 0] + boxes_np[:, 2]) / 2.0
    centers_y = (boxes_np[:, 1] + boxes_np[:, 3]) / 2.0
    widths = boxes_np[:, 2] - boxes_np[:, 0]
    
    # 1. 상악(Upper) / 하악(Lower) 분리 (Max Gap 기반 경계 추정)
    sorted_y = np.sort(centers_y)
    if len(sorted_y) > 1:
        gaps = np.diff(sorted_y)
        max_gap_idx = np.argmax(gaps)
        split_y = (sorted_y[max_gap_idx] + sorted_y[max_gap_idx + 1]) / 2.0
    else:
        split_y = np.median(centers_y)
    upper_mask = centers_y < split_y
    lower_mask = centers_y >= split_y
    
    labels = np.zeros(len(boxes), dtype=np.int64)
    
    # 2. 상악/하악별로 번호 부여 함수
    def process_arch(mask, is_upper):
        indices = np.where(mask)[0]
        if len(indices) == 0: return
        
        arch_centers_x = centers_x[indices]
        arch_widths = widths[indices]
        
        # X좌표 기준 오름차순 정렬 (이미지 좌측 -> 우측)
        sort_idx = np.argsort(arch_centers_x)
        sorted_indices = indices[sort_idx]
        sorted_x = arch_centers_x[sort_idx]
        sorted_w = arch_widths[sort_idx]
        
        # 중심선 찾기: 이미지 중앙(image_width / 2)과 가장 가까운 x좌표
        center_line = image_width / 2.0
        
        # 이미지 좌측 = 환자 우측(Q1/Q4), 이미지 우측 = 환자 좌측(Q2/Q3)
        left_group_idx = np.where(sorted_x <= center_line)[0]
        right_group_idx = np.where(sorted_x > center_line)[0]
        
        avg_tooth_w = np.median(sorted_w) if len(sorted_w) > 0 else 50.0
        
        # 왼쪽 그룹 (중앙에서 바깥쪽으로 번호 부여)
        if len(left_group_idx) > 0:
            left_group = sorted_indices[left_group_idx]
            left_x = sorted_x[left_group_idx]
            
            # 중앙에서 가까운 순서로 순회 (역순)
            current_fdi = 11 if is_upper else 41
            prev_x = center_line
            for i in reversed(range(len(left_x))):
                idx = left_group[i]
                curr_x = left_x[i]
                # 간격 확인 (결손 치아 파악)
                gap = abs(prev_x - curr_x)
                
                # 중앙에서 첫번째 치아가 아니면서 간격이 1.5배 이상이면 결손으로 간주
                if gap > avg_tooth_w * 1.5 and current_fdi != (11 if is_upper else 41):
                    # 비어있는 치아 개수만큼 스킵 (단순화: 1개만 비었다고 가정하거나, gap 길이에 비례)
                    skip_count = int(np.round(gap / avg_tooth_w)) - 1
                    skip_count = max(1, skip_count)
                    current_fdi += skip_count
                
                # 유효한 FDI 번호까지만 기록 (사랑니까지)
                if (is_upper and current_fdi > 18) or (not is_upper and current_fdi > 48):
                    break
                    
                labels[idx] = current_fdi
                current_fdi += 1
                prev_x = curr_x
                    
        # 오른쪽 그룹 (중앙에서 바깥쪽으로 번호 부여)
        if len(right_group_idx) > 0:
            right_group = sorted_indices[right_group_idx]
            right_x = sorted_x[right_group_idx]
            
            # 중앙에서 가까운 순서로 순회 (정순)
            current_fdi = 21 if is_upper else 31
            prev_x = center_line
            for i in range(len(right_x)):
                idx = right_group[i]
                curr_x = right_x[i]
                gap = abs(curr_x - prev_x)
                
                if gap > avg_tooth_w * 1.5 and current_fdi != (21 if is_upper else 31):
                    skip_count = int(np.round(gap / avg_tooth_w)) - 1
                    skip_count = max(1, skip_count)
                    current_fdi += skip_count
                    
                if (is_upper and current_fdi > 28) or (not is_upper and current_fdi > 38):
                    break
                    
                labels[idx] = current_fdi
                current_fdi += 1
                prev_x = curr_x

    process_arch(upper_mask, is_upper=True)
    process_arch(lower_mask, is_upper=False)
    
    return torch.tensor(labels, dtype=torch.int64, device=boxes.device)


def assign_dual_row_fdi_labels(boxes, scores, class_ids, image_width, image_height):
    """
    Dual-row anatomical FDI assignment for 3-class pediatric dentition detections:
      - class 0 (permanent_erupted): assigned permanent FDI 11..48 via assign_fdi_labels
      - class 1 (deciduous): assigned deciduous FDI 51..85 (quadrants 5/6/7/8, positions 1..5)
      - class 2 (tooth_germ): mapped to successor permanent FDI 11..48 by horizontal proximity
        within the same arch/side against erupted deciduous teeth (51..85 -> 11..45) or midline slots.

    Returns:
      (fdi_labels_tensor, uncertain_flags_tensor)
    """
    n = len(boxes)
    if n == 0:
        return (
            torch.zeros(0, dtype=torch.int64, device=boxes.device),
            torch.zeros(0, dtype=torch.bool, device=boxes.device),
        )

    boxes_np = boxes.cpu().numpy() if hasattr(boxes, "cpu") else np.asarray(boxes, dtype=np.float32)
    scores_np = scores.cpu().numpy() if hasattr(scores, "cpu") else np.asarray(scores, dtype=np.float32)
    cls_np = class_ids.cpu().numpy().astype(int) if hasattr(class_ids, "cpu") else np.asarray(class_ids, dtype=int)

    centers_x = 0.5 * (boxes_np[:, 0] + boxes_np[:, 2])
    centers_y = 0.5 * (boxes_np[:, 1] + boxes_np[:, 3])
    widths = np.maximum(1.0, boxes_np[:, 2] - boxes_np[:, 0])

    # Estimate upper/lower arch boundary across all detections
    sorted_y = np.sort(centers_y)
    if len(sorted_y) > 1:
        gaps = np.diff(sorted_y)
        max_gap_idx = int(np.argmax(gaps))
        split_y = float(0.5 * (sorted_y[max_gap_idx] + sorted_y[max_gap_idx + 1]))
    else:
        split_y = float(image_height) / 2.0
    center_line = float(image_width) / 2.0

    labels = np.zeros(n, dtype=np.int64)
    uncertain = np.zeros(n, dtype=bool)

    perm_idx = np.where(cls_np == 0)[0]
    decid_idx = np.where(cls_np == 1)[0]
    germ_idx = np.where(cls_np == 2)[0]

    # 1) Permanent erupted teeth (class 0 -> 11..48)
    if len(perm_idx) > 0:
        perm_boxes_t = torch.as_tensor(boxes_np[perm_idx], dtype=torch.float32, device=boxes.device)
        perm_scores_t = torch.as_tensor(scores_np[perm_idx], dtype=torch.float32, device=boxes.device)
        perm_labels = assign_fdi_labels(perm_boxes_t, perm_scores_t, image_width, image_height)
        labels[perm_idx] = perm_labels.cpu().numpy().astype(np.int64)

    # 2) Deciduous teeth (class 1 -> 51..85)
    decid_to_perm = {
        51: 11, 52: 12, 53: 13, 54: 14, 55: 15,
        61: 21, 62: 22, 63: 23, 64: 24, 65: 25,
        71: 31, 72: 32, 73: 33, 74: 34, 75: 35,
        81: 41, 82: 42, 83: 43, 84: 44, 85: 45,
    }
    perm_ref_xs = [centers_x[i] for i in perm_idx if labels[i] in {11, 21, 31, 41}]
    midline_x = float(np.mean(perm_ref_xs)) if perm_ref_xs else center_line

    def _assign_deciduous_quadrant(q_indices, start_fdi, max_fdi, reverse_order):
        if len(q_indices) == 0:
            return
        order = np.argsort(centers_x[q_indices])
        ordered = q_indices[order]
        if reverse_order:
            ordered = ordered[::-1]
        med_w = float(np.median(widths[ordered])) if len(ordered) > 0 else 40.0
        curr_fdi = start_fdi
        prev_x = midline_x
        for idx in ordered:
            curr_x = float(centers_x[idx])
            gap = abs(curr_x - prev_x)
            if gap > med_w * 1.55 and curr_fdi != start_fdi:
                skip = max(1, int(np.round(gap / med_w)) - 1)
                curr_fdi += skip
            if curr_fdi > max_fdi:
                labels[idx] = 0
                uncertain[idx] = True
                continue
            labels[idx] = curr_fdi
            curr_fdi += 1
            prev_x = curr_x

    if len(decid_idx) > 0:
        d_upper = decid_idx[centers_y[decid_idx] < split_y]
        d_lower = decid_idx[centers_y[decid_idx] >= split_y]
        _assign_deciduous_quadrant(d_upper[centers_x[d_upper] <= midline_x], 51, 55, reverse_order=True)
        _assign_deciduous_quadrant(d_upper[centers_x[d_upper] > midline_x], 61, 65, reverse_order=False)
        _assign_deciduous_quadrant(d_lower[centers_x[d_lower] <= midline_x], 81, 85, reverse_order=True)
        _assign_deciduous_quadrant(d_lower[centers_x[d_lower] > midline_x], 71, 75, reverse_order=False)

    # 3) Tooth germs (class 2 -> successor permanent FDI 11..48 via dual-row geometry)
    assigned_germ_fdis = set()
    used_perm_fdis = {int(labels[i]) for i in perm_idx if labels[i] > 0}
    if len(germ_idx) > 0:
        for gi in germ_idx:
            gx = float(centers_x[gi])
            gy = float(centers_y[gi])
            gw = float(widths[gi])
            is_upper = gy < split_y
            is_right_patient = gx <= midline_x

            # Find closest deciduous tooth in same arch/side horizontally
            best_decid_fdi = None
            best_dist = float("inf")
            for di in decid_idx:
                dfdi = int(labels[di])
                if dfdi not in decid_to_perm:
                    continue
                d_upper = centers_y[di] < split_y
                d_right = centers_x[di] <= midline_x
                if d_upper != is_upper or d_right != is_right_patient:
                    continue
                dist = abs(float(centers_x[di]) - gx)
                if dist < best_dist:
                    best_dist = dist
                    best_decid_fdi = dfdi

            if best_decid_fdi is not None and best_dist <= max(gw * 1.6, 55.0):
                succ_fdi = decid_to_perm[best_decid_fdi]
                if succ_fdi not in used_perm_fdis and succ_fdi not in assigned_germ_fdis:
                    labels[gi] = succ_fdi
                    assigned_germ_fdis.add(succ_fdi)
                    continue

            # Fallback: nearest open slot in the quadrant (1..8) by horizontal order
            q_base = (10 if is_right_patient else 20) if is_upper else (40 if is_right_patient else 30)
            open_slots = [q_base + pos for pos in range(1, 9) if (q_base + pos) not in used_perm_fdis and (q_base + pos) not in assigned_germ_fdis]
            if not open_slots:
                labels[gi] = 0
                uncertain[gi] = True
                continue
            # Estimate position relative to midline using median tooth width
            est_w = float(np.median(widths)) if len(widths) > 0 else 45.0
            est_pos = max(1, min(8, int(round(abs(gx - midline_x) / max(est_w, 10.0) + 0.5))))
            best_slot = min(open_slots, key=lambda s: abs((s % 10) - est_pos))
            labels[gi] = best_slot
            assigned_germ_fdis.add(best_slot)
            uncertain[gi] = True

    return (
        torch.tensor(labels, dtype=torch.int64, device=boxes.device),
        torch.tensor(uncertain, dtype=torch.bool, device=boxes.device),
    )
