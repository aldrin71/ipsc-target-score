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
    import io
    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img)
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

# Mode switch: 1 photo for clean targets, 2 photos for targets with existing holes
clean_target = st.toggle("✨ Clean target (1 photo only — no Before photo needed)", value=True)

with st.expander("⚙️ Detection Settings"):
    diff_thresh = st.slider("Hole Sensitivity (Lower = catches fainter holes)", 15, 70, 35)
    min_circ = st.slider("Shape Strictness (Lower = catches jagged tears)", 0.10, 0.70, 0.35)
    calibre = st.number_input("Calibre / Hole Width (mm)", value=float(detect.CALIBRE_MM), step=0.5)

    detect.DIFF_THRESHOLD = diff_thresh
    detect.MIN_CIRCULARITY = min_circ
    detect.CALIBRE_MM = calibre
    detect.HOLE_RADIUS = calibre * detect.PX_PER_MM / 2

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

            lit = detect.even_light(after_flat)
            darkness = cv2.subtract(180, lit)

            border_kernel = np.ones((detect.EDGE_MARGIN * 2 + 1,) * 2, np.uint8)
            valid = cv2.erode(mask_a, border_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            darkness = cv2.bitwise_and(darkness, darkness, mask=valid)

            _, raw_mask = cv2.threshold(darkness, detect.DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)

            ink_eraser = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            debug_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, ink_eraser)

            contours, _ = cv2.findContours(debug_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            nominal = np.pi * detect.HOLE_RADIUS ** 2
            holes = []
            for c in contours:
                area = cv2.contourArea(c)
                if not detect.AREA_RANGE[0] * nominal <= area <= detect.AREA_RANGE[1] * nominal:
                    continue
                if 4 * np.pi * area / cv2.arcLength(c, True) ** 2 < detect.MIN_CIRCULARITY:
                    continue

                hull_area = cv2.contourArea(cv2.convexHull(c))
                if hull_area == 0 or (area / hull_area) < 0.72:
                    continue

                blob_mask = np.zeros_like(debug_mask)
                cv2.drawContours(blob_mask, [c], -1, 255, -1)
                _, max_dark, _, _ = cv2.minMaxLoc(darkness, mask=blob_mask)
                if max_dark < detect.DIFF_THRESHOLD + 25:
                    continue

                m = cv2.moments(c)
                holes.append((round(m["m10"] / m["m00"]), round(m["m01"] / m["m00"])))
            holes = sorted(holes, key=lambda p: (p[1], p[0]))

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

        # Draw scoring zones and green hit circles
        result = after_flat.copy()
        overlay = result.copy()
        for polygon in (detect.A_ZONE, detect.C_ZONE):
            cv2.polylines(overlay, [polygon.astype(np.int32)], True, (255, 0, 0), 3)
        result = cv2.addWeighted(overlay, 0.4, result, 0.6, 0)

        total_points = 0
        breakdown = {"A": 0, "C": 0, "D": 0}
        rows = []

        for i, (x, y) in enumerate(holes, 1):
            label, points = detect.score_hole(x, y)
            total_points += points
            breakdown[label] += 1
            rows.append({"Shot": i, "Zone": label, "Points": points})

            cv2.circle(result, (x, y), round(detect.HOLE_RADIUS) + 9, (0, 255, 0), 3)
            for colour, thickness in (((0, 0, 0), 5), ((0, 255, 0), 2)):
                cv2.putText(result, label, (x + 22, y + 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, colour, thickness, cv2.LINE_AA)

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Score", total_points)
        m2.metric("Alpha (A)", breakdown["A"])
        m3.metric("Charlie (C)", breakdown["C"])
        m4.metric("Delta (D)", breakdown["D"])

        # Thumb-friendly action buttons right below the score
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
