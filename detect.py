"""Find and score NEW bullet holes in handheld phone photos on IPSC Classic targets."""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_upright(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# ---- Target geometry (overridden dynamically by app.py toggles) ------------
PX_PER_MM = 2
TARGET_W_MM, TARGET_H_MM = 450, 570
CALIBRE_MM = 9.0

W, H = TARGET_W_MM * PX_PER_MM, TARGET_H_MM * PX_PER_MM
HOLE_RADIUS = CALIBRE_MM * PX_PER_MM / 2

# ---- Detection tuning ------------------------------------------------------
DIFF_THRESHOLD = 35
MIN_CIRCULARITY = 0.35
AREA_RANGE = (0.25, 3.5)
EDGE_MARGIN = 6
EXPECTED_HOLES = None

FOLDER = Path(__file__).resolve().parent


def norm_poly(pts):
    """Convert normalized (0.0 - 1.0) coordinates to pixel coordinates."""
    return np.array([(x * W, y * H) for x, y in pts], np.float32)


A_ZONE = norm_poly([
    (0.450, 0.055), (0.550, 0.055),
    (0.658, 0.345), (0.658, 0.480),
    (0.550, 0.610), (0.450, 0.610),
    (0.342, 0.480), (0.342, 0.345)
])

C_ZONE = norm_poly([
    (0.345, 0.015), (0.655, 0.015),
    (0.818, 0.335), (0.815, 0.585),
    (0.612, 0.785), (0.388, 0.785),
    (0.190, 0.585), (0.185, 0.335)
])


def candidate_masks(img):
    """Separate brown/tan cardboard from similar-colored backgrounds using edges, shadow rims, and color."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)

    # 1. Border background color distance
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)

    # 2. Center cardboard color distance (assumes target is roughly near the center of the photo)
    h, w = gray.shape
    center_patch = lab[int(h * 0.35):int(h * 0.65), int(w * 0.35):int(w * 0.65)]
    center_dist = np.linalg.norm(lab - np.median(center_patch.reshape(-1, 3), axis=0), axis=2)

    # 3. Saturation & warmth channels
    pale_cardboard = np.clip(lab[:, :, 0] - 0.8 * hsv[:, :, 1] + 100, 0, 255).astype(np.uint8)
    sat = hsv[:, :, 1].astype(np.uint8)

    otsu = cv2.THRESH_BINARY + cv2.THRESH_OTSU
    for channel in (np.clip(center_dist, 0, 255).astype(np.uint8),
                    np.clip(dist, 0, 255).astype(np.uint8),
                    sat, pale_cardboard, lab[:, :, 1].astype(np.uint8), gray):
        _, m = cv2.threshold(channel, 0, 255, otsu)
        # Fill interior holes (like square pasters) so the cardboard becomes one solid octagon
        filled = m.copy()
        cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, cnts, -1, 255, -1)
        yield filled

        inv = cv2.bitwise_not(m)
        cnts_inv, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(inv, cnts_inv, -1, 255, -1)
        yield inv

    # 4. Physical cardboard thickness drop-shadow rim (Canny edges -> bridge gaps -> fill interior)
    for low, high in ((20, 70), (35, 110)):
        edges = cv2.Canny(gray, low, high)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        closed = cv2.dilate(closed, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rim_fill = np.zeros_like(gray)
        for c in cnts:
            if cv2.contourArea(c) > 0.05 * w * h:
                cv2.drawContours(rim_fill, [c], -1, 255, -1)
        yield rim_fill



def find_outline(img):
    """Return the best target-proportioned contour and its vertices, or None."""
    scale = min(1.0, 1600 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    best = None
    expected_ratio = W / H

    for mask in candidate_masks(small):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            area = cv2.contourArea(c)
            if not (0.015 * w * h < area < 0.92 * w * h):
                continue

            x, y, bw, bh = cv2.boundingRect(c)
            if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
                continue

            box_ratio = bw / max(bh, 1)
            if not (expected_ratio * 0.50 <= box_ratio <= expected_ratio * 1.45):
                continue

            hull_area = cv2.contourArea(cv2.convexHull(c))
            if hull_area == 0 or (area / hull_area) < 0.75:
                continue

            length = cv2.arcLength(c, True)
            for eps in np.linspace(0.005, 0.04, 28):
                poly = cv2.approxPolyDP(c, eps * length, True)
                if 6 <= len(poly) <= 14 and cv2.contourArea(poly) > 0.88 * area:
                    ratio_err = abs(box_ratio - expected_ratio)
                    octagon_bonus = 1.2 if len(poly) == 8 else 1.0
                    score = area * (1.0 - 0.5 * ratio_err) * octagon_bonus
                    if best is None or score > best[0]:
                        best = (score, c, poly)
                    break

    if best is None:
        return None
    return (best[1].reshape(-1, 2) / scale).astype(np.float32), \
           (best[2].reshape(-1, 2) / scale).astype(np.float32)


def bounding_quad(contour, poly):
    """Corners TL, TR, BR, BL of the rectangle formed by the top/right/bottom/left edges."""
    centre = poly.mean(axis=0)
    idx = [int(np.argmin(np.linalg.norm(contour - p, axis=1))) for p in poly]
    edges = {}
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        mid = (p + q) / 2 - centre
        d = q - p
        if abs(d[0]) >= abs(d[1]):
            side = "top" if mid[1] < 0 else "bottom"
            squareness = abs(d[0]) / np.linalg.norm(d)
        else:
            side = "left" if mid[0] < 0 else "right"
            squareness = abs(d[1]) / np.linalg.norm(d)
        a, b = sorted((idx[i], idx[(i + 1) % len(poly)]))
        seg = contour[a:b + 1]
        if len(seg) > len(contour) / 2:
            seg = np.concatenate([contour[b:], contour[:a + 1]])
        trim = len(seg) // 10
        if side not in edges or squareness > edges[side][0]:
            edges[side] = (squareness, seg[trim:len(seg) - trim])
    if len(edges) != 4:
        return None
    lines = {k: cv2.fitLine(v[1], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
             for k, v in edges.items()}

    def cross(a, b):
        (vx, vy, x, y), (ux, uy, p, q) = lines[a], lines[b]
        t = ((p - x) * uy - (q - y) * ux) / (vx * uy - vy * ux)
        return [x + t * vx, y + t * vy]

    return np.array([cross("top", "left"), cross("top", "right"),
                     cross("bottom", "right"), cross("bottom", "left")], np.float32)

def detect_white_noshoot(img):
    """Find an overlapping white No-Shoot octagon by low saturation & high lightness (allows edge contact)."""
    scale = min(1.0, 1600 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    # White No-Shoot has high Lightness (L > 130) and low Saturation (S < 75)
    # Brown cardboard and oak wood both have Saturation > 85
    white_mask = cv2.bitwise_and(
        cv2.inRange(lab[:, :, 0], 130, 255),
        cv2.inRange(hsv[:, :, 1], 0, 75)
    )
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    expected_ratio = W / H
    best = None

    for c in contours:
        area = cv2.contourArea(c)
        if not (0.10 * w * h < area < 0.85 * w * h):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        box_ratio = bw / max(bh, 1)
        if not (expected_ratio * 0.60 <= box_ratio <= expected_ratio * 1.40):
            continue
        hull_area = cv2.contourArea(cv2.convexHull(c))
        if hull_area > 0 and (area / hull_area) > 0.85:
            if best is None or area > best[0]:
                best = (area, c)

    if best is None:
        return None

    full_mask = np.zeros(img.shape[:2], np.uint8)
    full_c = (best[1].reshape(-1, 2) / scale).astype(np.int32)
    cv2.fillPoly(full_mask, [full_c], 255)
    return full_c.astype(np.float32), None, full_mask




def flatten(img, name, manual=False):
    """Warp the brown scoring target to W x H, reconstructing its full box if covered by a white No-Shoot."""
    noshoot = detect_white_noshoot(img)
    expected_ratio = W / H

    if noshoot is not None:
        ns_contour, _, ns_mask = noshoot
        ns_x, ns_y, ns_w, ns_h = cv2.boundingRect(ns_contour.astype(np.int32))
        ns_dilated = cv2.dilate(ns_mask, np.ones((25, 25), np.uint8))

        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Sample pixels immediately bordering the upper half of the white No-Shoot (the exposed brown shoulders)
        ring = cv2.dilate(ns_dilated, np.ones((45, 45), np.uint8))
        ring[ns_dilated > 0] = 0
        ring[ns_y + int(ns_h * 0.45):, :] = 0  # Only look around the upper 45%

        sample_pixels = lab[ring > 0]
        if len(sample_pixels) > 50:
            target_lab = np.median(sample_pixels, axis=0)
            color_dist = np.linalg.norm(lab - target_lab, axis=2)
            brown_mask = (color_dist < 38).astype(np.uint8) * 255
        else:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            brown_mask = cv2.inRange(hsv, (5, 30, 50), (30, 150, 210))

        brown_mask[ns_dilated > 0] = 0

        # Restrict search to the region around/above the white No-Shoot
        roi = np.zeros_like(brown_mask)
        y_min = max(0, ns_y - int(ns_h * 0.60))
        y_max = min(img.shape[0], ns_y + int(ns_h * 0.60))
        x_min = max(0, ns_x - int(ns_w * 0.55))
        x_max = min(img.shape[1], ns_x + int(ns_w * 1.45))
        roi[y_min:y_max, x_min:x_max] = 255
        brown_mask = cv2.bitwise_and(brown_mask, roi)
        brown_mask = cv2.morphologyEx(brown_mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

        contours, _ = cv2.findContours(brown_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [c for c in contours if cv2.contourArea(c) > 0.008 * ns_w * ns_h]

        if valid_contours:
            all_brown = np.vstack(valid_contours)
            bx, by, bw, bh = cv2.boundingRect(all_brown)
            if (bx + bw) - (ns_x + ns_w) >= ns_x - bx:
                x1 = float(bx + bw)
                x0 = x1 - float(ns_w)
            else:
                x0 = float(bx)
                x1 = x0 + float(ns_w)
            y0 = float(by)
            y1 = y0 + float(ns_h)
        else:
            # Safe fallback: align directly to the upper-right of the white No-Shoot so it never errors out
            x0, y0 = float(ns_x), max(0.0, float(ns_y - int(ns_h * 0.25)))
            x1, y1 = x0 + float(ns_w), y0 + float(ns_h)
            all_brown = ns_contour

        quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
        M = cv2.getPerspectiveTransform(quad, dst)

        mask = np.full((H, W), 255, np.uint8)
        ns_flat = cv2.warpPerspective(ns_dilated, M, (W, H))
        mask[ns_flat > 0] = 0
        return M, mask, quad, all_brown.reshape(-1, 2).astype(np.float32)

    # Normal path (no white No-Shoot present)
    found = find_outline(img)
    if not found:
        return None
    contour, poly = found
    quad = bounding_quad(contour, poly)
    if quad is None:
        return None
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    mask = np.zeros((H, W), np.uint8)
    flat = cv2.perspectiveTransform(contour[None], M)[0]
    cv2.fillPoly(mask, [np.round(flat).astype(np.int32)], 255)
    return M, mask, quad, contour



    # Normal path (no white No-Shoot present)
    found = find_outline(img)
    if not found:
        return None
    contour, poly = found
    quad = bounding_quad(contour, poly)
    if quad is None:
        return None
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    mask = np.zeros((H, W), np.uint8)
    flat = cv2.perspectiveTransform(contour[None], M)[0]
    cv2.fillPoly(mask, [np.round(flat).astype(np.int32)], 255)
    return M, mask, quad, contour


def warp(img, M):
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR)


def even_light(img):
    """Grayscale with shadows and exposure differences removed (cardboard = 180)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    small = cv2.resize(gray, (W // 10, H // 10), interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small.astype(np.uint8), 9)
    light = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (W, H))
    return np.clip(gray * 180 / np.maximum(light, 1), 0, 255).astype(np.uint8)


def orb_homography(src, dst, src_mask=None, dst_mask=None):
    orb = cv2.ORB_create(5000, fastThreshold=7)
    k1, d1 = orb.detectAndCompute(src, src_mask)
    k2, d2 = orb.detectAndCompute(dst, dst_mask)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 10:
        return None
    M, inliers = cv2.findHomography(
        np.float32([k1[m.queryIdx].pt for m in good]),
        np.float32([k2[m.trainIdx].pt for m in good]), cv2.RANSAC, 3.0)
    return M if M is not None and inliers.sum() >= 10 else None


def align_after(before_flat, mask_b, after, after_info):
    """Return (homography after-photo -> flat view, warped after mask)."""
    gray_b = even_light(before_flat)
    gray_b[mask_b == 0] = 0
    region = cv2.dilate(mask_b, np.ones((31, 31), np.uint8)) > 0

    def prepare(M):
        flat = even_light(warp(after, M))
        if after_info:
            m = warp(after_info[1], M @ np.linalg.inv(after_info[0]))
        else:
            m = mask_b
        flat[m < 128] = 0
        return flat, m

    def score(M):
        return np.corrcoef(gray_b[region], prepare(M)[0][region])[0, 1]

    candidates = []
    if after_info:
        M0 = after_info[0]
        candidates.append(M0)
        flat = warp(after, M0)
        fix = orb_homography(even_light(flat), even_light(before_flat), None, mask_b)
        if fix is not None:
            candidates.append(fix @ M0)
    direct = orb_homography(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY),
                            even_light(before_flat), None, mask_b)
    if direct is not None:
        candidates.append(direct)
    if not candidates:
        sys.exit("Could not align after photo.")

    M = max(candidates, key=score)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    try:
        _, E = cv2.findTransformECC(gray_b, prepare(M)[0], np.eye(3, dtype=np.float32),
                                    cv2.MOTION_HOMOGRAPHY, criteria, None, 5)
        refined = np.linalg.inv(E) @ M
        if score(refined) >= score(M):
            M = refined
    except cv2.error:
        pass
    return M, prepare(M)[1]


def find_new_holes(before_flat, after_flat, mask_b, mask_a):
    kernel = np.ones((EDGE_MARGIN * 2 + 1,) * 2, np.uint8)
    valid = cv2.erode(cv2.bitwise_and(mask_b, mask_a), kernel,
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    old = cv2.erode(even_light(before_flat), np.ones((7, 7), np.uint8))
    diff = cv2.subtract(cv2.GaussianBlur(old, (3, 3), 0),
                        cv2.GaussianBlur(even_light(after_flat), (3, 3), 0))
    diff = cv2.bitwise_and(diff, diff, mask=valid)
    _, mask = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    nominal = np.pi * HOLE_RADIUS ** 2
    holes = []
    for c in contours:
        area = cv2.contourArea(c)
        if not AREA_RANGE[0] * nominal <= area <= AREA_RANGE[1] * nominal:
            continue
        if 4 * np.pi * area / cv2.arcLength(c, True) ** 2 < MIN_CIRCULARITY:
            continue
        m = cv2.moments(c)
        holes.append((round(m["m10"] / m["m00"]), round(m["m01"] / m["m00"])))
    return sorted(holes, key=lambda p: (p[1], p[0])), mask


def score_hole(x, y):
    """Line-break rule: a hole touching a zone line gets the higher zone."""
    for label, points, polygon in (("A", 5, A_ZONE), ("C", 3, C_ZONE)):
        if cv2.pointPolygonTest(polygon, (float(x), float(y)), True) >= -HOLE_RADIUS:
            return label, points
    return "D", 1

