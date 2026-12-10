
from pathlib import Path
import socket
import subprocess
import sys
import time

app_path = Path("/content/project/app/demo_app.py")
app_path.parent.mkdir(parents=True, exist_ok=True)

clean_app_code = '''import time
import cv2
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Field-PDD Studio",
    layout="wide",
)


def to_rgb_uint8(arr) -> np.ndarray:
    fallback = np.zeros((64, 64, 3), dtype=np.uint8)
    if arr is None:
        return fallback
    if hasattr(arr, "convert"):
        try:
            rgb = np.asarray(arr.convert("RGB"), dtype=np.uint8)
            return rgb if rgb.size > 0 else fallback
        except Exception:
            return fallback
    try:
        img = np.asarray(arr)
    except Exception:
        return fallback
    if img.size == 0:
        return fallback
    img = np.squeeze(img)
    if img.ndim < 2:
        return fallback
    if img.ndim > 3:
        img = img.reshape(img.shape[-2], img.shape[-1])
    if np.issubdtype(img.dtype, np.floating) and not np.all(np.isfinite(img)):
        img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    if img.dtype == np.bool_:
        img = img.astype(np.uint8) * 255
    elif img.dtype != np.uint8:
        f = img.astype(np.float32)
        mn, mx = float(f.min()), float(f.max())
        if mx <= 1.0 and mn >= 0.0:
            img = (f * 255.0).clip(0, 255).astype(np.uint8)
        elif mx > mn:
            if mn < 0.0 or mx > 255.0:
                img = (((f - mn) / (mx - mn)) * 255.0).clip(0, 255).astype(np.uint8)
            else:
                img = f.clip(0, 255).astype(np.uint8)
        else:
            img = np.full(f.shape, int(np.clip(mn, 0, 255)), dtype=np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    c = img.shape[2]
    if c == 3:
        return np.ascontiguousarray(img, dtype=np.uint8)
    if c == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    if c == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
    return np.ascontiguousarray(img[:, :, :3], dtype=np.uint8)


def ensure_display_rgb(arr) -> np.ndarray:
    return to_rgb_uint8(arr)


def rgb_to_png_bytes(rgb_arr: np.ndarray) -> bytes:
    rgb = ensure_display_rgb(rgb_arr)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return b""
    return buf.tobytes()


def make_unseen_sample(scenario: str) -> np.ndarray:
    """Generate distinct unseen evaluation BGR images to test generalization and failure modes."""
    h, w = 256, 256
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)

    if scenario == "Unseen: Low-Light Contrast":
        target = np.clip(
            35 + 45 * np.sin(x / 18.0) * np.cos(y / 22.0) + 18 * np.sin((x + y) / 10.0),
            10,
            115,
        )
        rgb = np.stack(
            [
                np.clip(target * 0.85, 0, 255),
                np.clip(target * 1.15, 0, 255),
                np.clip(target * 0.75, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if scenario == "Unseen: Specular Glare (Failure Case)":
        base = np.clip(
            75 + 55 * np.sin(x / 20.0) * np.cos(y / 20.0),
            20,
            160,
        ).astype(np.float32)
        glare = np.exp(-(((x - 165.0) ** 2 + (y - 85.0) ** 2) / (2.0 * 36.0**2))) * 220.0
        rgb = np.stack(
            [
                np.clip(base * 0.9 + glare, 0, 255),
                np.clip(base * 1.1 + glare, 0, 255),
                np.clip(base * 0.8 + glare, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    rng = np.random.default_rng(2026)
    base = 95 + 65 * np.sin(x / 15.0) + 45 * np.cos(y / 17.0)
    fine_ripples = 28 * np.sin(x * 0.7) * np.cos(y * 0.7)
    rgb = np.stack(
        [
            np.clip(base * 0.8 + fine_ripples, 0, 255),
            np.clip(base * 1.1 + fine_ripples, 0, 255),
            np.clip(base * 0.85 + fine_ripples, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    mask_salt = rng.random((h, w)) < 0.04
    mask_pepper = rng.random((h, w)) < 0.04
    rgb[mask_salt] = 255
    rgb[mask_pepper] = 0
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def enhance_lab_l(
    bgr_img: np.ndarray,
    gamma: float = 1.0,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
):
    rgb = to_rgb_uint8(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    inv_gamma = 1.0 / max(float(gamma), 1e-3)
    lut = np.array(
        [((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)],
        dtype=np.uint8,
    )
    l_gamma = cv2.LUT(l_ch, lut)
    gamma_rgb = cv2.cvtColor(cv2.merge([l_gamma, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid), int(tile_grid)),
    )
    l_enh = clahe.apply(l_gamma)
    enh_rgb = cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    return gamma_rgb, enh_rgb


def add_salt_and_pepper(
    bgr_img: np.ndarray,
    prob: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = bgr_img.copy()
    rnd = rng.random(noisy.shape[:2])
    noisy[rnd < (prob / 2.0)] = 0
    noisy[rnd > (1.0 - prob / 2.0)] = 255
    return noisy


def normalize_to_u8(arr: np.ndarray, fallback_shape, normalize: bool = True) -> np.ndarray:
    a = np.squeeze(np.asarray(arr, dtype=np.float32))
    if a.size == 0:
        return np.zeros(fallback_shape, dtype=np.uint8)
    if not np.all(np.isfinite(a)):
        a = np.nan_to_num(a, nan=0.0, posinf=255.0, neginf=0.0)
    if normalize and float(a.max()) > float(a.min()):
        a = (a - float(a.min())) / (float(a.max()) - float(a.min())) * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


def compute_segmentation_mask(
    rgb_img: np.ndarray,
    seg_algo: str,
    thresh_val: int = 127,
    block_val: int = 31,
    c_offset: int = 5,
    edge_norm: bool = True,
):
    gray = cv2.cvtColor(ensure_display_rgb(rgb_img), cv2.COLOR_RGB2GRAY)
    mask_out = np.zeros_like(gray, dtype=np.uint8)
    otsu_val = None

    if seg_algo == "Otsu Threshold":
        otsu_ret, mask_out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_val = float(otsu_ret)
    elif seg_algo == "Global Threshold":
        _, mask_out = cv2.threshold(gray, int(thresh_val), 255, cv2.THRESH_BINARY)
    elif seg_algo == "Adaptive Mean":
        blk = int(block_val) if int(block_val) % 2 == 1 else int(block_val) + 1
        mask_out = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blk, int(c_offset)
        )
    elif seg_algo == "Sobel Gradient":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mask_out = normalize_to_u8(cv2.magnitude(gx, gy), gray.shape, normalize=edge_norm)
    elif seg_algo == "Laplacian Edges":
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        mask_out = normalize_to_u8(lap, gray.shape, normalize=edge_norm)

    mask_u8 = np.clip(np.squeeze(np.asarray(mask_out)), 0, 255).astype(np.uint8)
    if mask_u8.shape != gray.shape:
        mask_u8 = cv2.resize(
            mask_u8, (gray.shape[1], gray.shape[0]), interpolation=np.INTER_NEAREST
        )

    bin_cutoff = int(thresh_val) if seg_algo == "Global Threshold" else 1
    mask_bin = ((mask_u8 >= bin_cutoff).astype(np.uint8)) * 255
    return gray, mask_bin, otsu_val


def build_colored_overlay(
    base_rgb: np.ndarray,
    mask_bin: np.ndarray,
    chosen_rgb: tuple[int, int, int],
    overlay_alpha: float,
):
    rgb = ensure_display_rgb(base_rgb)
    active = mask_bin > 0
    colored = rgb.copy()
    if np.any(active):
        tint = np.zeros_like(rgb, dtype=np.float32)
        tint[:, :, 0] = chosen_rgb[0]
        tint[:, :, 1] = chosen_rgb[1]
        tint[:, :, 2] = chosen_rgb[2]
        blended = rgb.astype(np.float32) * (1.0 - float(overlay_alpha)) + tint * float(overlay_alpha)
        colored[active] = np.clip(blended[active], 0, 255).astype(np.uint8)
    active_count = int(np.count_nonzero(active))
    coverage_pct = (float(active_count) / float(active.size)) * 100.0 if active.size else 0.0
    return colored, active_count, coverage_pct


COLOR_MAP = {
    "Neon Green": (0, 230, 118),
    "Coral Red": (255, 59, 48),
    "Amber Gold": (255, 193, 7),
    "Cyan": (0, 229, 255),
}

if "demo_start_ts" not in st.session_state:
    st.session_state.demo_start_ts = time.time()

st.title("Field-PDD Studio")

with st.expander("Demo Story & Time Limit Guide (3:00 Total)", expanded=True):
    time_budget_sec = st.slider("Time Limit (seconds)", 60, 300, 180, 15, key="story_budget")
    elapsed_sec = int(time.time() - st.session_state.demo_start_ts)
    col_t1, col_t2, col_t3, col_t4 = st.columns(4)
    col_t1.metric("Elapsed", f"{elapsed_sec // 60}:{elapsed_sec % 60:02d}")
    col_t2.metric("Target Budget", f"{time_budget_sec // 60}:{time_budget_sec % 60:02d}")
    col_t3.markdown("**00:00 - 00:45 | Unseen Input**\\nShow an unseen image & why lighting/noise shifts baselines.")
    col_t4.markdown("**00:45 - 03:00 | Fix & Failure**\\nRun Enhancement/Restoration/Pipeline, then inspect a real Failure Case.")
    if st.button("Reset Demo Timer", key="reset_timer_btn"):
        st.session_state.demo_start_ts = time.time()
        st.rerun()

with st.sidebar:
    st.header("Unseen Input & Controls")
    uploaded = st.file_uploader(
        "Upload an unseen image (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
        key="shared_uploader",
    )
    unseen_preset = st.selectbox(
        "Unseen Test Sample (when no upload)",
        [
            "Unseen: Low-Light Contrast",
            "Unseen: Specular Glare (Failure Case)",
            "Unseen: Heavy Noise + Fine Texture",
        ],
        key="unseen_preset_sel",
    )
    gamma_val = st.slider("Gamma", 0.2, 3.0, 1.0, 0.1, key="shared_gamma")
    clip_val = st.slider("CLAHE Clip Limit", 0.5, 8.0, 2.0, 0.5, key="shared_clip")
    grid_size = st.slider("CLAHE Grid Size", 2, 16, 8, 2, key="shared_grid")
    sp_prob = st.slider("Salt & Pepper Noise Prob", 0.0, 0.25, 0.05, 0.01, key="shared_sp")

if uploaded is not None:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    source_label = f"Unseen Upload: {uploaded.name}"
else:
    img_bgr = make_unseen_sample(unseen_preset)
    source_label = unseen_preset

orig_rgb = to_rgb_uint8(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
st.info(f"**Active Input:** {source_label} — evaluated without prior tuning on this exact sample.")

tabs = st.tabs([
    "Enhancement",
    "Restoration",
    "Segmentation & Edge Overlays",
    "Pipeline",
    "Failure Case",
])

with tabs[0]:
    st.caption("Gamma correction and CLAHE contrast enhancement on the LAB lightness channel.")
    gamma_rgb, enh_rgb = enhance_lab_l(
        img_bgr,
        gamma=gamma_val,
        clip_limit=clip_val,
        tile_grid=grid_size,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Original (Unseen)**")
        st.image(ensure_display_rgb(orig_rgb), width="stretch")
    with c2:
        st.markdown(f"**Gamma ({gamma_val:.1f}) on L**")
        st.image(ensure_display_rgb(gamma_rgb), width="stretch")
    with c3:
        st.markdown(f"**Gamma ({gamma_val:.1f}) + CLAHE ({clip_val:.1f})**")
        st.image(ensure_display_rgb(enh_rgb), width="stretch")

with tabs[1]:
    st.caption("Impulse noise removal via Median filter followed by Gamma + CLAHE enhancement.")
    noisy_bgr = add_salt_and_pepper(img_bgr, prob=sp_prob)
    median_bgr = cv2.medianBlur(noisy_bgr, 7)
    _, restored_rgb = enhance_lab_l(
        median_bgr,
        gamma=gamma_val,
        clip_limit=clip_val,
        tile_grid=grid_size,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"**Noisy (S&P p={sp_prob:.2f})**")
        st.image(ensure_display_rgb(cv2.cvtColor(noisy_bgr, cv2.COLOR_BGR2RGB)), width="stretch")
    with c2:
        st.markdown("**Median Filter (k=7)**")
        st.image(ensure_display_rgb(cv2.cvtColor(median_bgr, cv2.COLOR_BGR2RGB)), width="stretch")
    with c3:
        st.markdown("**Median (7) + Gamma + CLAHE**")
        st.image(ensure_display_rgb(restored_rgb), width="stretch")

with tabs[2]:
    st.caption("Thresholding, edge detectors, and transparent colored overlays on the active unseen sample.")
    s1, s2, s3 = st.columns(3)
    with s1:
        seg_algo_t2 = st.selectbox(
            "Segmentation / Edge Mode",
            ["Otsu Threshold", "Global Threshold", "Adaptive Mean", "Sobel Gradient", "Laplacian Edges"],
            key="tab2_seg_mode",
        )
        edge_norm_t2 = st.checkbox("Normalize Gradient / Laplacian", value=True, key="tab2_seg_norm")
    with s2:
        thresh_val_t2 = st.slider("Threshold (for Global)", 0, 255, 127, 1, key="tab2_seg_th")
        block_val_t2 = st.slider("Adaptive Block Size (odd)", 3, 61, 31, 2, key="tab2_seg_blk")
        c_offset_t2 = st.slider("Adaptive C Offset", -25, 25, 5, 1, key="tab2_seg_c")
    with s3:
        overlay_color_t2 = st.selectbox(
            "Highlight Color",
            ["Neon Green", "Coral Red", "Amber Gold", "Cyan"],
            key="tab2_seg_col",
        )
        overlay_alpha_t2 = st.slider("Overlay Opacity", 0.05, 0.95, 0.45, 0.05, key="tab2_seg_alp")

    gray_t2, mask_bin_t2, otsu_t2 = compute_segmentation_mask(
        orig_rgb,
        seg_algo=seg_algo_t2,
        thresh_val=thresh_val_t2,
        block_val=block_val_t2,
        c_offset=c_offset_t2,
        edge_norm=edge_norm_t2,
    )
    colored_t2, active_t2, cov_t2 = build_colored_overlay(
        orig_rgb, mask_bin_t2, COLOR_MAP[overlay_color_t2], overlay_alpha_t2
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Active Pixels", f"{active_t2:,}")
    m2.metric("Coverage Ratio", f"{cov_t2:.2f}%")
    m3.metric("Otsu Auto Threshold", f"{otsu_t2:.0f} / 255" if otsu_t2 is not None else "N/A")
    m4.metric("Resolution", f"{gray_t2.shape[1]} x {gray_t2.shape[0]}")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Original (Unseen)**")
        st.image(ensure_display_rgb(orig_rgb), width="stretch")
    with c2:
        st.markdown("**Binary / Edge Mask**")
        st.image(ensure_display_rgb(mask_bin_t2), width="stretch")
        st.download_button(
            "Download Mask (PNG)",
            data=rgb_to_png_bytes(mask_bin_t2),
            file_name="segmentation_mask.png",
            mime="image/png",
            key="dl_mask_tab2",
        )
    with c3:
        st.markdown(f"**Colored Overlay ({overlay_color_t2})**")
        st.image(ensure_display_rgb(colored_t2), width="stretch")
        st.download_button(
            "Download Overlay (PNG)",
            data=rgb_to_png_bytes(colored_t2),
            file_name="segmentation_overlay.png",
            mime="image/png",
            key="dl_overlay_tab2",
        )

with tabs[3]:
    st.caption("End-to-end sequential workflow on the unseen input: Noisy Input -> Median Restoration -> LAB Enhancement -> Segmentation Overlay.")

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        median_k = st.slider("Median Kernel Size (odd)", 3, 15, 7, 2, key="pipe_med_k")
        apply_restoration = st.checkbox("Include Noise + Median Step", value=True, key="pipe_use_rest")
    with p2:
        pipe_seg_algo = st.selectbox(
            "Pipeline Segmentation / Edge",
            ["Otsu Threshold", "Global Threshold", "Adaptive Mean", "Sobel Gradient", "Laplacian Edges"],
            key="pipe_seg_mode",
        )
        pipe_edge_norm = st.checkbox("Normalize Edge Map", value=True, key="pipe_edge_norm")
    with p3:
        pipe_thresh = st.slider("Global Threshold", 0, 255, 127, 1, key="pipe_th")
        pipe_block = st.slider("Adaptive Block Size", 3, 61, 31, 2, key="pipe_blk")
        pipe_c = st.slider("Adaptive C Offset", -25, 25, 5, 1, key="pipe_c")
    with p4:
        pipe_color = st.selectbox(
            "Pipeline Overlay Color",
            ["Neon Green", "Coral Red", "Amber Gold", "Cyan"],
            key="pipe_col",
        )
        pipe_alpha = st.slider("Pipeline Overlay Opacity", 0.05, 0.95, 0.45, 0.05, key="pipe_alp")

    if apply_restoration:
        stage_noisy_bgr = add_salt_and_pepper(img_bgr, prob=sp_prob)
        k_odd = int(median_k) if int(median_k) % 2 == 1 else int(median_k) + 1
        stage_restored_bgr = cv2.medianBlur(stage_noisy_bgr, k_odd)
    else:
        stage_noisy_bgr = img_bgr.copy()
        stage_restored_bgr = img_bgr.copy()

    _, stage_enh_rgb = enhance_lab_l(
        stage_restored_bgr,
        gamma=gamma_val,
        clip_limit=clip_val,
        tile_grid=grid_size,
    )

    _, mask_bin_p, _ = compute_segmentation_mask(
        stage_enh_rgb,
        seg_algo=pipe_seg_algo,
        thresh_val=pipe_thresh,
        block_val=pipe_block,
        c_offset=pipe_c,
        edge_norm=pipe_edge_norm,
    )
    stage_overlay_rgb, active_p, cov_p = build_colored_overlay(
        stage_enh_rgb, mask_bin_p, COLOR_MAP[pipe_color], pipe_alpha
    )

    pm1, pm2, pm3 = st.columns(3)
    pm1.metric("Pipeline Active Pixels", f"{active_p:,}")
    pm2.metric("Pipeline Coverage", f"{cov_p:.2f}%")
    pm3.metric("Stages Executed", "4 Stages" if apply_restoration else "3 Stages")

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.markdown("**1. Input / Noisy**")
        st.image(ensure_display_rgb(cv2.cvtColor(stage_noisy_bgr, cv2.COLOR_BGR2RGB)), width="stretch")
    with sc2:
        st.markdown("**2. Restored (Median)**")
        st.image(ensure_display_rgb(cv2.cvtColor(stage_restored_bgr, cv2.COLOR_BGR2RGB)), width="stretch")
    with sc3:
        st.markdown("**3. Enhanced (Gamma + CLAHE)**")
        st.image(ensure_display_rgb(stage_enh_rgb), width="stretch")
    with sc4:
        st.markdown(f"**4. Segmented ({pipe_color})**")
        st.image(ensure_display_rgb(stage_overlay_rgb), width="stretch")
        st.download_button(
            "Download Final Output (PNG)",
            data=rgb_to_png_bytes(stage_overlay_rgb),
            file_name="pipeline_final_output.png",
            mime="image/png",
            key="dl_final_pipe",
        )

with tabs[4]:
    st.caption("Demonstrate a concrete failure mode (glare/high-contrast/noise over-triggering) and compare with a mitigated setting.")
    f1, f2, f3 = st.columns(3)
    with f1:
        fail_algo = st.selectbox(
            "Brittle / Naive Detector",
            ["Laplacian Edges", "Sobel Gradient", "Adaptive Mean", "Otsu Threshold"],
            key="fail_algo_sel",
        )
    with f2:
        mit_med_k = st.slider("Mitigation Median Kernel", 3, 15, 7, 2, key="mit_med_k")
        mit_clip = st.slider("Mitigation CLAHE Clip", 0.5, 5.0, 1.5, 0.5, key="mit_clip")
    with f3:
        mit_c = st.slider("Mitigation Adaptive C", 0, 25, 12, 1, key="mit_c")

    _, fail_mask, _ = compute_segmentation_mask(
        orig_rgb,
        seg_algo=fail_algo,
        thresh_val=127,
        block_val=15,
        c_offset=0,
        edge_norm=True,
    )
    fail_overlay, fail_px, fail_cov = build_colored_overlay(
        orig_rgb, fail_mask, COLOR_MAP["Coral Red"], 0.60
    )

    k_mit = int(mit_med_k) if int(mit_med_k) % 2 == 1 else int(mit_med_k) + 1
    mit_bgr = cv2.medianBlur(img_bgr, k_mit)
    _, mit_enh_rgb = enhance_lab_l(mit_bgr, gamma=gamma_val, clip_limit=mit_clip, tile_grid=grid_size)
    _, mit_mask, _ = compute_segmentation_mask(
        mit_enh_rgb,
        seg_algo="Adaptive Mean" if fail_algo in ("Laplacian Edges", "Sobel Gradient") else fail_algo,
        thresh_val=150,
        block_val=35,
        c_offset=mit_c,
        edge_norm=True,
    )
    mit_overlay, mit_px, mit_cov = build_colored_overlay(
        mit_enh_rgb, mit_mask, COLOR_MAP["Neon Green"], 0.45
    )

    fm1, fm2, fm3 = st.columns(3)
    fm1.metric("Failure Active Pixels", f"{fail_px:,}", delta=f"{fail_cov:.1f}% coverage", delta_color="inverse")
    fm2.metric("Mitigated Active Pixels", f"{mit_px:,}", delta=f"{mit_cov - fail_cov:+.1f}% vs failure")
    fm3.metric("Failure Root Cause", "Glare / Fine Noise Spikes")

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        st.markdown("**Unseen Input**")
        st.image(ensure_display_rgb(orig_rgb), width="stretch")
    with fc2:
        st.markdown(f"**Failure Case ({fail_algo})**")
        st.image(ensure_display_rgb(fail_overlay), width="stretch")
    with fc3:
        st.markdown("**Mitigated Output (Denoised + Tuned)**")
        st.image(ensure_display_rgb(mit_overlay), width="stretch")

    st.warning(
        "**Why it fails:** Second-order derivatives (`Laplacian`), unsmoothed gradients, or low `C` in `Adaptive Mean` amplify specular glare and micro-texture noise on unseen images into false-positive masks. "
        "**How to mitigate:** Apply median smoothing before contrast stretching, cap CLAHE clip limit to avoid over-amplifying glare, and increase `Adaptive C Offset`."
    )
'''

app_path.write_text(clean_app_code, encoding="utf-8")
compile(app_path.read_text(encoding="utf-8"), str(app_path), "exec")

subprocess.run(["pkill", "-9", "-f", "streamlit"], check=False)
time.sleep(1)

log_path = Path("/content/streamlit.log")
with log_path.open("w", encoding="utf-8") as lf:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            "8501",
            "--server.address",
            "0.0.0.0",
            "--server.headless",
            "true",
            "--server.enableCORS",
            "false",
            "--server.enableXsrfProtection",
            "false",
            "--browser.gatherUsageStats",
            "false",
        ],
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

ready = False
for _ in range(25):
    if proc.poll() is not None:
        break
    try:
        with socket.create_connection(("127.0.0.1", 8501), timeout=1.0):
            ready = True
            break
    except OSError:
        time.sleep(0.5)

print("Updated App Ready:", ready, "| PID:", proc.pid)
if not ready:
    print(log_path.read_text(encoding="utf-8")[-1500:])
