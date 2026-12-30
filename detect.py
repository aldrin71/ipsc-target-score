"""Find and score NEW bullet holes in handheld phone photos.

Usage:  python detect.py            automatic target detection
        python detect.py --click    click the corners yourself if detection fails
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

def load_upright(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# ---- Target geometry (Adjusted for your ~150 x 190 mm printed target) ------
PX_PER_MM = 5
TARGET_W_MM, TARGET_H_MM = 150, 190    # Matches your ~0.79 aspect ratio
CALIBRE_MM = 9.0                       # Or measure the actual width of your holes in mm

W, H = TARGET_W_MM * PX_PER_MM, TARGET_H_MM * PX_PER_MM     # 750 x 950
HOLE_RADIUS = CALIBRE_MM * PX_PER_MM / 2

# ---- Detection tuning (Relaxed for torn paper holes) -----------------------
DIFF_THRESHOLD = 35      # Slightly more sensitive to catch lighter shadows in tears
MIN_CIRCULARITY = 0.30   # Lowered from 0.60 because torn paper flaps aren't round
AREA_RANGE = (0.2, 4.0)  # Wider range to catch both clean punches and jagged tears
EDGE_MARGIN = 11
EXPECTED_HOLES = None


FOLDER = Path(__file__).resolve().parent


FOLDER = Path(__file__).resolve().parent


# --- REPLACE centred_box AND OLD A_ZONE/C_ZONE WITH THIS ---
def norm_poly(pts):
    """Convert normalized (0.0 - 1.0) coordinates to pixel coordinates."""
    return np.array([(x * W, y * H) for x, y in pts], np.float32)


# ----------------------------------------------------------
A_ZONE = norm_poly([
    (0.450, 0.055), (0.550, 0.055),   # Top flat edge (exact match)
    (0.658, 0.345), (0.658, 0.480),   # Right vertical edge (bottom bend raised to meet ink)
    (0.550, 0.610), (0.450, 0.610),   # Bottom flat edge (lifted 0.8% onto the black line)
    (0.342, 0.480), (0.342, 0.345)    # Left vertical edge (bottom bend raised to meet ink)
])

C_ZONE = norm_poly([
    (0.345, 0.015), (0.655, 0.015),   # Top flat edge
    (0.818, 0.335), (0.815, 0.585),   # Right vertical edge (top corner lowered & widened onto ink)
    (0.612, 0.785), (0.388, 0.785),   # Bottom flat edge
    (0.190, 0.585), (0.185, 0.335)    # Left vertical edge (top corner lowered & bottom nudged in)
])


def load(name):
    path = FOLDER / name
    if not path.exists():
        sys.exit(f"Could not read {path}")
    return load_upright(path)



# ---- Target outline --------------------------------------------------------
def candidate_masks(img):
    """Several ways of separating tan cardboard from dirt, grass, wood, or indoor walls."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)

    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)

    # Works for both white printed targets and tan/brown range cardboard
    pale_cardboard = np.clip(lab[:, :, 0] - 0.8 * hsv[:, :, 1] + 100, 0, 255).astype(np.uint8)
    warm_cardboard = np.clip(lab[:, :, 1] + lab[:, :, 2] - 128, 0, 255).astype(np.uint8)
    sat = hsv[:, :, 1].astype(np.uint8)

    otsu = cv2.THRESH_BINARY + cv2.THRESH_OTSU
    for channel in (np.clip(dist, 0, 255).astype(np.uint8), warm_cardboard,
                    pale_cardboard, sat, lab[:, :, 2].astype(np.uint8), gray):
        _, m = cv2.threshold(channel, 0, 255, otsu)
        yield m
        yield cv2.bitwise_not(m)

    # Adaptive threshold handles harsh sunlight & shadows across outdoor berms
    adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 51, 5)
    yield adapt
    yield cv2.bitwise_not(adapt)

    edges = cv2.Canny(gray, 30, 100)
    yield cv2.dilate(edges, np.ones((5, 5), np.uint8))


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
            # Wider ratio tolerance (0.50 to 1.45) handles both Classic (0.79) and Metric (0.60)
            if not (expected_ratio * 0.50 <= box_ratio <= expected_ratio * 1.45):
                continue

            hull_area = cv2.contourArea(cv2.convexHull(c))
            # Lowered to 0.75 so wooden target stands/sticks at the bottom don't reject the target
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
    """Corners TL,TR,BR,BL of the rectangle formed by the top/right/bottom/left edges.

    For an octagon these corners are off the cardboard, where the extended
    straight edges meet, so the chamfer size does not need to be known.
    """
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
        # Contour points belonging to this edge (the shorter way round)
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


def click_quad(img, name):
    """Manual fallback: click TL, TR, BR, BL (where the straight edges would meet)."""
    scale = min(1.0, 900 / max(img.shape[:2]))
    view = cv2.resize(img, None, fx=scale, fy=scale)
    pts = []

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))
            cv2.circle(view, (x, y), 5, (0, 0, 255), -1)

    title = f"{name}: click TL, TR, BR, BL (Esc quits)"
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_click)
    while len(pts) < 4:
        cv2.imshow(title, view)
        if cv2.waitKey(30) == 27:
            sys.exit("Cancelled")
    cv2.destroyAllWindows()
    return np.array(pts, np.float32)


def flatten(img, name, manual=False):
    """Warp the photo to W x H. Returns (homography, outline mask, corners, contour)."""
    contour = quad = None
    if manual:
        quad = click_quad(img, name)
    else:
        found = find_outline(img)
        if found:
            contour, poly = found
            quad = bounding_quad(contour, poly)
    if quad is None:
        return None
    top, right, bottom, left = [np.linalg.norm(quad[(i + 1) % 4] - quad[i])
                                for i in range(4)]
    ratio = (top + bottom) / (left + right)
    if abs(ratio / (W / H) - 1) > 0.15:
        print(f"Warning: {name} target looks {ratio:.2f} wide/high, expected "
              f"{W / H:.2f}. Check TARGET_W_MM/TARGET_H_MM and warped_debug.jpg.")
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    mask = np.zeros((H, W), np.uint8)
    if contour is None:
        mask[:] = 255
    else:
        flat = cv2.perspectiveTransform(contour[None], M)[0]
        cv2.fillPoly(mask, [np.round(flat).astype(np.int32)], 255)
    return M, mask, quad, contour


# ---- Alignment -------------------------------------------------------------
def warp(img, M):
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR)


def even_light(img):
    """Grayscale with shadows and exposure differences removed (cardboard = 180)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    small = cv2.resize(gray, (W // 10, H // 10), interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small.astype(np.uint8), 9)     # ignores holes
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
        M0 = after_info[0]                              # outline only
        candidates.append(M0)
        flat = warp(after, M0)
        fix = orb_homography(even_light(flat), even_light(before_flat),
                             None, mask_b)              # outline + ORB
        if fix is not None:
            candidates.append(fix @ M0)
    direct = orb_homography(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY),
                            even_light(before_flat), None, mask_b)
    if direct is not None:
        candidates.append(direct)                       # ORB only
    if not candidates:
        sys.exit("Could not align real_after.jpg. Try: python detect.py --click")

    M = max(candidates, key=score)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    try:
        _, E = cv2.findTransformECC(gray_b, prepare(M)[0], np.eye(3, dtype=np.float32),
                                    cv2.MOTION_HOMOGRAPHY, criteria, None, 5)
        refined = np.linalg.inv(E) @ M
        if score(refined) >= score(M):
            M = refined
    except cv2.error:
        print("Note: ECC did not converge, using the unrefined alignment.")
    quality = score(M)
    if quality < 0.5:
        print(f"Warning: weak alignment ({quality:.2f}). Check warped_debug.jpg.")
    return M, prepare(M)[1]


# ---- Holes and scoring -----------------------------------------------------
def find_new_holes(before_flat, after_flat, mask_b, mask_a):
    kernel = np.ones((EDGE_MARGIN * 2 + 1,) * 2, np.uint8)
    valid = cv2.erode(cv2.bitwise_and(mask_b, mask_a), kernel,
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # Min-filtering "before" grows old holes and marks so they cancel fully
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
    return "D", 1          # only holes on the cardboard are detected


def debug_image(before, info, before_flat, after_flat):
    photo = before.copy()
    _, _, quad, contour = info
    thick = max(2, max(photo.shape[:2]) // 400)
    if contour is not None:
        cv2.polylines(photo, [contour.astype(np.int32)], True, (0, 255, 0), thick)
    cv2.polylines(photo, [quad.astype(np.int32)], True, (0, 0, 255), thick)
    photo = cv2.resize(photo, (round(photo.shape[1] * H / photo.shape[0]), H))
    gap = np.full((H, 20, 3), 255, np.uint8)
    return np.hstack([photo, gap, before_flat, gap, after_flat])


def main():
    manual = "--click" in sys.argv
    before, after = load("real_before.jpg"), load("real_after.jpg")

    info_b = flatten(before, "real_before.jpg", manual)
    if info_b is None:
        sys.exit("No target outline found in real_before.jpg. "
                 "Try: python detect.py --click")
    M_b, mask_b = info_b[0], info_b[1]
    before_flat = warp(before, M_b)

    info_a = flatten(after, "real_after.jpg", manual)
    if info_a is None:
        print("Note: no outline in real_after.jpg, aligning by features only.")
    M_a, mask_a = align_after(before_flat, mask_b, after, info_a)
    after_flat = warp(after, M_a)
    cv2.imwrite(str(FOLDER / "warped_debug.jpg"),
                debug_image(before, info_b, before_flat, after_flat))

    holes, diff_mask = find_new_holes(before_flat, after_flat, mask_b, mask_a)
    cv2.imwrite(str(FOLDER / "debug_mask.jpg"), diff_mask)

    result = after_flat.copy()
    overlay = result.copy()
    for polygon in (A_ZONE, C_ZONE):
        cv2.polylines(overlay, [polygon.astype(np.int32)], True, (255, 0, 0), 3)
    result = cv2.addWeighted(overlay, 0.4, result, 0.6, 0)

    print(f"Found {len(holes)} new hole(s)")
    total = 0
    for i, (x, y) in enumerate(holes, 1):
        label, points = score_hole(x, y)
        total += points
        print(f"Hole {i}: x={x / PX_PER_MM:.0f} mm, y={y / PX_PER_MM:.0f} mm, "
              f"zone={label}, points={points}")
        cv2.circle(result, (x, y), round(HOLE_RADIUS) + 9, (0, 255, 0), 3)
        for colour, thickness in (((0, 0, 0), 5), ((0, 255, 0), 2)):
            cv2.putText(result, label, (x + 22, y + 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, colour, thickness, cv2.LINE_AA)
    print(f"Total: {total} points")
    cv2.imwrite(str(FOLDER / "result.jpg"), result)
    if EXPECTED_HOLES is not None and len(holes) != EXPECTED_HOLES:
        print(f"Warning: expected {EXPECTED_HOLES}. Check debug_mask.jpg.")


if __name__ == "__main__":
    main()
