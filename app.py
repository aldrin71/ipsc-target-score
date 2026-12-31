import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

import detect

st.set_page_config(page_title="IPSC Target Scorer", page_icon="🎯", layout="centered")
st.title("🎯 IPSC Target Scorer")

# Initialize session state for seamless photo cycling without clicking tiny 'X' buttons
if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0
if "saved_before_bytes" not in st.session_state:
    st.session_state.saved_before_bytes = None

def reset_all():
    st.session_state.upload_key += 1
    st.session_state.saved_before_bytes = None

def promote_after_to_before(after_bytes):
    st.session_state.saved_before_bytes = after_bytes
    st.session_state.upload_key += 1

def read_image_bytes(raw_bytes):
    """Convert raw image bytes into an upright OpenCV BGR image."""
    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img)
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

def configure_target(is_full_size, calibre_mm, diff_thresh, min_circ):
    """Update detect.py geometry and thresholds based on target type."""
    if is_full_size:
        detect.PX_PER_MM = 2
        detect.TARGET_W_MM, detect.TARGET_H_MM = 450, 570
    else:
        detect.PX_PER_MM = 5
        detect.TARGET_W_MM, detect.TARGET_H_MM = 150, 190

    detect.W = detect.TARGET_W_MM * detect.PX_PER_MM
    detect.H = detect.TARGET_H_MM * detect.PX_PER_MM
    detect.CALIBRE_MM = calibre_mm
    detect.HOLE_RADIUS = calibre_mm * detect.PX_PER_MM / 2
    detect.DIFF_THRESHOLD = diff_thresh
    detect.MIN_CIRCULARITY = min_circ

    # Rebuild A and C zone polygons to match the active W x H dimensions
    detect.A_ZONE = detect.norm_poly([
        (0.450, 0.055), (0.550, 0.055),
        (0.658, 0.345), (0.658, 0.480),
        (0.550, 0.610), (0.450, 0.610),
        (0.342, 0.480), (0.342, 0.345)
    ])
    detect.C_ZONE = detect.norm_poly([
        (0.345, 0.015), (0.655, 0.015),
        (0.818, 0.335), (0.815, 0.585),
        (0.612, 0.785), (0.388, 0.785),
        (0.190, 0.585), (0.185, 0.335)
    ])

# Top toggles for Target Size and Shooting Mode
col_t1, col_t2 = st.columns(2)
with col_t1:
    full_size = st.toggle("📏 Full-Size Cardboard (450×570 mm)", value=True)
with col_t2:
    clean_target = st.toggle("✨ Clean Target (1 photo only)", value=True)

with st.expander("⚙️ Detection & Stage Settings"):
    req_hits = st.number_input("Required Hits on Target (0 = disable auto-miss)", min_value=0, max_value=20, value=2, step=1)
    diff_thresh = st.slider("Hole Sensitivity (Lower = catches fainter holes)", 15, 70, 35)
    min_circ = st.slider("Shape Strictness (Lower = catches jagged tears)", 0.10, 0.70, 0.35)
    calibre = st.number_input("Calibre / Hole Width (mm)", value=9.0, step=0.5)

configure_target(full_size, calibre, diff_thresh, min_circ)

k = st.session_state.upload_key
before_bytes = None
after_bytes = None

if clean_target:
    after_file = st.file_uploader(
        "📸 Snap or Upload Target Photo",
        type=["jpg", "jpeg", "png"],
        key=f"clean_after_{k}"
    )
    if after_file is not None:
        after_bytes = after_file.getvalue()
else:
    col1, col2 = st.columns(2)
    with col1:
        if st.session_state.saved_before_bytes is not None:
            st.success("✅ Using previous After photo as Before")
            before_bytes = st.session_state.saved_before_bytes
            if st.button("Change Before Photo"):
                st.session_state.saved_before_bytes = None
                st.rerun()
        else:
            before_file = st.file_uploader(
                "1. Before Photo",
                type=["jpg", "jpeg", "png"],
                key=f"before_{k}"
            )
            if before_file is not None:
                before_bytes = before_file.getvalue()
    with col2:
        after_file = st.file_uploader(
            "2. After Photo",
            type=["jpg", "jpeg", "png"],
            key=f"after_{k}"
        )
        if after_file is not None:
            after_bytes = after_file.getvalue()

ready = (after_bytes is not None) if clean_target else (before_bytes is not None and after_bytes is not None)

if ready:
    with st.spinner("Detecting target and scoring hits..."):
        after = read_image_bytes(after_bytes)

        if clean_target:
            info_a = detect.flatten(after, "after")
            if info_a is None:
                st.error("❌ Could not find the target outline. Ensure all edges of the target are visible in the photo.")
                st.stop()
            M_a, mask_a = info_a[0], info_a[1]
            after_flat = detect.warp(after, M_a)

            norm_img = after_flat.copy()
            valid_pixels = norm_img[mask_a > 0]
            if len(valid_pixels) > 0:
                norm_img[mask_a == 0] = np.median(valid_pixels, axis=0).astype(np.uint8)

            gray_norm = cv2.cvtColor(norm_img, cv2.COLOR_BGR2GRAY)
            local_bg = cv2.medianBlur(gray_norm, 31)
            darkness = cv2.subtract(local_bg, gray_norm)

            border_kernel = np.ones((21, 21), np.uint8)
            valid = cv2.erode(mask_a, border_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            darkness = cv2.bitwise_and(darkness, darkness, mask=valid)

            _, raw_mask = cv2.threshold(darkness, detect.DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)

            ink_eraser = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            debug_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, ink_eraser)

            contours, _ = cv2.findContours(debug_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            nominal = np.pi * detect.HOLE_RADIUS ** 2
            holes = []
            for c in contours:
                area = cv2.contourArea(c)
                if not 0.04 * nominal <= area <= detect.AREA_RANGE[1] * nominal:
                    continue
                perim = cv2.arcLength(c, True)
                if perim == 0 or (4 * np.pi * area / (perim ** 2)) < min(0.28, detect.MIN_CIRCULARITY):
                    continue

                hull_area = cv2.contourArea(cv2.convexHull(c))
                if hull_area == 0 or (area / hull_area) < 0.55:
                    continue

                m = cv2.moments(c)
                if m["m00"] == 0:
                    continue
                cx, cy = round(m["m10"] / m["m00"]), round(m["m01"] / m["m00"])
                holes.append((cx, cy))
            holes = sorted(holes, key=lambda p: (p[1], p[0]))
            ns_holes = detect.find_noshoot_holes(after, M_a)

        else:
            before = read_image_bytes(before_bytes)
            info_b = detect.flatten(before, "before")
            if info_b is None:
                st.error("❌ Could not find the target outline in the Before photo.")
                st.stop()

            M_b, mask_b = info_b[0], info_b[1]
            before_flat = detect.warp(before, M_b)

            info_a = detect.flatten(after, "after")
            try:
                M_a, mask_a = detect.align_after(before_flat, mask_b, after, info_a)
            except SystemExit:
                st.error("❌ Could not align the After photo with the Before photo.")
                st.stop()

            after_flat = detect.warp(after, M_a)
            holes, debug_mask = detect.find_new_holes(before_flat, after_flat, mask_b, mask_a)
            ns_holes = []

        # Draw scoring zones and green hit circles
        result = after_flat.copy()
        overlay = result.copy()
        for polygon in (detect.A_ZONE, detect.C_ZONE):
            cv2.polylines(overlay, [polygon.astype(np.int32)], True, (255, 0, 0), 3)
        result = cv2.addWeighted(overlay, 0.4, result, 0.6, 0)

        raw_points = 0
        breakdown = {"A": 0, "C": 0, "D": 0}
        rows = []

        for i, (x, y) in enumerate(holes, 1):
            label, points = detect.score_hole(x, y)
            raw_points += points
            breakdown[label] += 1
            rows.append({"Shot": i, "Zone": label, "Points": points})

            cv2.circle(result, (x, y), round(detect.HOLE_RADIUS) + 9, (0, 255, 0), 3)
            for colour, thickness in (((0, 0, 0), 5), ((0, 255, 0), 2)):
                cv2.putText(result, label, (x + 22, y + 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, colour, thickness, cv2.LINE_AA)

        # Draw red circles and 'NS' labels on white No-Shoot hits
        for j, (nx, ny) in enumerate(ns_holes, 1):
            rows.append({"Shot": f"NS-{j}", "Zone": "No-Shoot", "Points": -10})
            cv2.circle(result, (nx, ny), round(detect.HOLE_RADIUS) + 9, (0, 0, 255), 3)
            for colour, thickness in (((0, 0, 0), 5), ((0, 0, 255), 2)):
                cv2.putText(result, "NS", (nx + 22, ny + 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, colour, thickness, cv2.LINE_AA)

        # Automatic Misses + No-Shoot Hits + Manual Procedural Penalties (-10 pts each)
        auto_misses = max(0, req_hits - len(holes)) if req_hits > 0 else 0

        st.divider()
        pen_col1, pen_col2, pen_col3 = st.columns(3)
        with pen_col1:
            misses = st.number_input(
                "❌ Misses (-10)",
                min_value=0,
                value=auto_misses,
                step=1,
                key=f"miss_{k}_{len(holes)}"
            )
        with pen_col2:
            noshoot_hits = st.number_input(
                "🛑 No-Shoot (-10)",
                min_value=0,
                value=len(ns_holes),
                step=1,
                key=f"ns_{k}_{len(ns_holes)}"
            )
        with pen_col3:
            procedurals = st.number_input(
                "⚠️ Proc. (-10)",
                min_value=0,
                value=0,
                step=1,
                key=f"proc_{k}"
            )

        penalty_points = (misses + noshoot_hits + procedurals) * 10
        net_points = max(0, raw_points - penalty_points)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Net Score", net_points, delta=f"-{penalty_points} pen" if penalty_points > 0 else None, delta_color="inverse")
        m2.metric("Alpha (A)", breakdown["A"])
        m3.metric("Charlie (C)", breakdown["C"])
        m4.metric("Delta (D)", breakdown["D"])

        # Hit Factor calculator using Net Score
        hf_col1, hf_col2 = st.columns([2, 1])
        with hf_col1:
            stage_time = st.number_input(
                "⏱️ Stage Time (seconds)",
                min_value=0.00,
                value=0.00,
                step=0.01,
                format="%.2f",
                key=f"time_{k}"
            )
        with hf_col2:
            hit_factor = (net_points / stage_time) if stage_time > 0 else 0.0
            st.metric("Hit Factor", f"{hit_factor:.4f}")

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if not clean_target:
                st.button(
                    "➡️ Next String (Keep Holes)",
                    on_click=promote_after_to_before,
                    args=(after_bytes,),
                    use_container_width=True
                )
        with btn_col2:
            st.button(
                "🔄 Clear & Start Fresh",
                on_click=reset_all,
                use_container_width=True
            )

        st.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), caption="Scored Target", use_container_width=True)

        if rows:
            st.table(rows)
        else:
            st.warning("No holes detected. Try lowering Hole Sensitivity in Detection Settings.")

        with st.expander("🔍 View Hole Detection Mask (Debug)"):
            st.image(debug_mask, caption="White blobs = shapes considered as holes", use_container_width=True)
