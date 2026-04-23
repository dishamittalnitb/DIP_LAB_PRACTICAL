"""
Morphological Processing Toolkit — Binary Image Analyzer
A complete Streamlit app for morphological image processing using OpenCV + NumPy.
"""

import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image
import io

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Morphological Processing Toolkit",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — Dark Lab Aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0a0c10;
    color: #e2e8f0;
}

/* Header */
.main-title {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #e879f9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}
.subtitle {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #475569;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 2px;
}

/* Metric Cards */
.metric-card {
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 4px 0;
}
.metric-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: #38bdf8;
}

/* Section headers */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: #818cf8;
    text-transform: uppercase;
    letter-spacing: 0.2em;
    border-bottom: 1px solid #1e293b;
    padding-bottom: 6px;
    margin: 16px 0 8px 0;
}

/* Image labels */
.img-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #64748b;
    text-align: center;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 4px;
}

/* Kernel display */
.kernel-display {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 6px;
    padding: 10px;
    color: #38bdf8;
    line-height: 1.6;
}

/* Timing badge */
.timing-badge {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    background: #0f2942;
    border: 1px solid #0369a1;
    color: #38bdf8;
    border-radius: 4px;
    padding: 2px 8px;
    display: inline-block;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #080b12;
    border-right: 1px solid #1e293b;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}

/* Streamlit overrides */
.stSelectbox label, .stSlider label, .stRadio label {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.7rem !important;
    color: #94a3b8 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.stButton > button {
    background: linear-gradient(135deg, #0369a1, #4f46e5);
    color: white;
    border: none;
    border-radius: 6px;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    padding: 8px 16px;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* Dividers */
hr { border-color: #1e293b !important; }

/* Image captions */
.stImage > div > img {
    border-radius: 6px;
    border: 1px solid #1e293b;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_image(uploaded_file) -> np.ndarray:
    """Load uploaded image file as a NumPy BGR array (cached by file bytes)."""
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return img


def to_grayscale(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def threshold_image(gray: np.ndarray, method: str, thresh_val: int) -> tuple[np.ndarray, int]:
    """
    Apply thresholding to produce a binary image.
    Returns (binary_image, used_threshold_value).
    """
    if method == "Otsu's Automatic":
        used_thresh, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
    else:  # Manual
        used_thresh, binary = cv2.threshold(
            gray, thresh_val, 255, cv2.THRESH_BINARY
        )
    return binary, int(used_thresh)


def build_kernel(shape_name: str, ksize: int) -> np.ndarray:
    """Build a structuring element (kernel) given shape name and size."""
    shape_map = {
        "Rectangle": cv2.MORPH_RECT,
        "Ellipse": cv2.MORPH_ELLIPSE,
        "Cross": cv2.MORPH_CROSS,
    }
    cv_shape = shape_map[shape_name]
    kernel = cv2.getStructuringElement(cv_shape, (ksize, ksize))
    return kernel


def apply_morphology(binary: np.ndarray, operation: str, kernel: np.ndarray) -> np.ndarray:
    """Apply the selected morphological operation."""
    ops = {
        "Dilation":  lambda b, k: cv2.dilate(b, k),
        "Erosion":   lambda b, k: cv2.erode(b, k),
        "Opening":   lambda b, k: cv2.morphologyEx(b, cv2.MORPH_OPEN, k),
        "Closing":   lambda b, k: cv2.morphologyEx(b, cv2.MORPH_CLOSE, k),
    }
    return ops[operation](binary, kernel)


def extract_boundary(binary: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Boundary extraction:  Boundary = Original Binary - Eroded Image
    """
    eroded = cv2.erode(binary, kernel)
    boundary = cv2.subtract(binary, eroded)
    return boundary


def colorize_components(binary: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Run connected component analysis and assign unique colors.
    Returns (colored_bgr_image, num_objects_excluding_background).
    """
    num_labels, labels = cv2.connectedComponents(binary)
    # num_labels includes background (label 0)
    num_objects = num_labels - 1

    # Create a color image
    colored = np.zeros((*labels.shape, 3), dtype=np.uint8)

    # Assign a distinct HSV color to each component (skip background=0)
    for label in range(1, num_labels):
        hue = int((label * 180 / max(num_labels, 1)) % 180)
        color_hsv = np.uint8([[[hue, 220, 210]]])
        color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0].tolist()
        colored[labels == label] = color_bgr

    return colored, num_objects


def overlay_boundary(bgr_original: np.ndarray, boundary: np.ndarray) -> np.ndarray:
    """Overlay boundary (white) on the original color image in cyan."""
    overlay = bgr_original.copy()
    overlay[boundary == 255] = [0, 230, 230]  # Cyan highlight
    return overlay


def ndarray_to_png_bytes(img: np.ndarray) -> bytes:
    """Encode a NumPy image to PNG bytes for download."""
    if len(img.shape) == 2:
        # Grayscale → encode directly
        success, buf = cv2.imencode(".png", img)
    else:
        success, buf = cv2.imencode(".png", img)
    return buf.tobytes() if success else b""


def kernel_to_str(kernel: np.ndarray) -> str:
    """Pretty-print a kernel as a string grid."""
    rows = []
    for row in kernel:
        rows.append("  " + "  ".join("█" if v else "·" for v in row))
    return "\n".join(rows)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR to RGB for Streamlit display."""
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


# ─────────────────────────────────────────────
# Sidebar Controls
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown('<p class="main-title">🧠 MORPH</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Binary Image Analyzer</p>', unsafe_allow_html=True)
    st.markdown("---")

    # ── Upload
    st.markdown('<p class="section-header">01 · Image Input</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload image (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # ── Thresholding
    st.markdown('<p class="section-header">02 · Thresholding</p>', unsafe_allow_html=True)
    thresh_method = st.radio(
        "Method",
        ["Manual Slider", "Otsu's Automatic"],
        horizontal=False,
    )
    thresh_val = 127
    if thresh_method == "Manual Slider":
        thresh_val = st.slider("Threshold value", 0, 255, 127, step=1)

    st.markdown("---")

    # ── Structuring Element
    st.markdown('<p class="section-header">03 · Structuring Element</p>', unsafe_allow_html=True)
    se_shape = st.selectbox("Shape", ["Rectangle", "Ellipse", "Cross"])
    ksize = st.select_slider("Kernel size", options=[3, 5, 7, 9], value=5)

    st.markdown("---")

    # ── Morphological Operation
    st.markdown('<p class="section-header">04 · Operation</p>', unsafe_allow_html=True)
    morph_op = st.selectbox(
        "Operation",
        ["Dilation", "Erosion", "Opening", "Closing"],
    )

    st.markdown("---")

    # ── Display Toggles (Bonus)
    st.markdown('<p class="section-header">05 · Overlay Toggles</p>', unsafe_allow_html=True)
    show_boundary = st.toggle("Show Boundary Extraction", value=True)
    show_components = st.toggle("Show Connected Components", value=True)
    show_overlay = st.toggle("Show Boundary Overlay", value=True)


# ─────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────

st.markdown('<p class="main-title">🧠 Morphological Processing Toolkit</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Binary Image Analyzer · OpenCV + NumPy</p>', unsafe_allow_html=True)
st.markdown("---")

if uploaded_file is None:
    # Landing state
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px; color: #334155;">
        <div style="font-size:4rem;">🖼️</div>
        <div style="font-family:'Space Mono',monospace; font-size:0.9rem; margin-top:12px; color:#475569;">
            Upload an image in the sidebar to begin analysis
        </div>
        <div style="font-family:'DM Sans',sans-serif; font-size:0.8rem; margin-top:8px; color:#334155;">
            Supports JPG · PNG · Up to 1080p
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─── Load & Process ────────────────────────────

t_start = time.perf_counter()

# 1. Load
bgr = load_image(uploaded_file)
h, w = bgr.shape[:2]

# 2. Grayscale
gray = to_grayscale(bgr)

# 3. Threshold → Binary
binary, used_thresh = threshold_image(gray, thresh_method, thresh_val)

# 4. Build kernel
kernel = build_kernel(se_shape, ksize)

# 5. Morphological operation
morph_result = apply_morphology(binary, morph_op, kernel)

# 6. Boundary extraction
boundary = extract_boundary(binary, kernel)
boundary_overlay = overlay_boundary(bgr, boundary)

# 7. Connected components
cc_colored, num_objects = colorize_components(morph_result)

t_end = time.perf_counter()
proc_ms = (t_end - t_start) * 1000

# ─── Metrics Row ──────────────────────────────

col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
with col_m1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Image Size</div>
        <div class="metric-value" style="font-size:1rem;">{w}×{h}</div>
    </div>""", unsafe_allow_html=True)
with col_m2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Threshold Used</div>
        <div class="metric-value">{used_thresh}</div>
    </div>""", unsafe_allow_html=True)
with col_m3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Kernel Size</div>
        <div class="metric-value">{ksize}×{ksize}</div>
    </div>""", unsafe_allow_html=True)
with col_m4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Objects Found</div>
        <div class="metric-value" style="color:#e879f9;">{num_objects}</div>
    </div>""", unsafe_allow_html=True)
with col_m5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Proc. Time</div>
        <div class="metric-value" style="color:#4ade80; font-size:1rem;">{proc_ms:.1f} ms</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Row 1: Original | Grayscale | Binary | Morph Output ──

st.markdown('<p class="section-header">Pipeline — Preprocessing</p>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.image(bgr_to_rgb(bgr), use_container_width=True)
    st.markdown('<p class="img-label">Original</p>', unsafe_allow_html=True)

with c2:
    st.image(gray, use_container_width=True, clamp=True)
    st.markdown('<p class="img-label">Grayscale</p>', unsafe_allow_html=True)

with c3:
    st.image(binary, use_container_width=True, clamp=True)
    st.markdown(f'<p class="img-label">Binary · T={used_thresh}</p>', unsafe_allow_html=True)

with c4:
    st.image(morph_result, use_container_width=True, clamp=True)
    st.markdown(f'<p class="img-label">{morph_op} Output</p>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Kernel Info ──────────────────────────────

with st.expander("🔲 Structuring Element Details", expanded=False):
    kcol1, kcol2 = st.columns([1, 2])
    with kcol1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Shape</div>
            <div style="font-family:'Space Mono',monospace; color:#e2e8f0; font-size:0.9rem;">{se_shape}</div>
        </div>
        <div class="metric-card" style="margin-top:6px;">
            <div class="metric-label">Size</div>
            <div style="font-family:'Space Mono',monospace; color:#e2e8f0; font-size:0.9rem;">{ksize} × {ksize}</div>
        </div>
        <div class="metric-card" style="margin-top:6px;">
            <div class="metric-label">Active Pixels</div>
            <div style="font-family:'Space Mono',monospace; color:#38bdf8; font-size:0.9rem;">{int(kernel.sum())} / {ksize*ksize}</div>
        </div>
        """, unsafe_allow_html=True)
    with kcol2:
        st.markdown(f'<div class="kernel-display">{kernel_to_str(kernel)}</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Row 2: Boundary & Components ────────────

if show_boundary or show_components:
    st.markdown('<p class="section-header">Analysis — Boundary & Components</p>', unsafe_allow_html=True)
    b_cols = []
    if show_boundary:
        b_cols.append("boundary")
    if show_overlay:
        b_cols.append("overlay")
    if show_components:
        b_cols.append("components")

    n_cols = len(b_cols) if b_cols else 1
    grid = st.columns(n_cols)

    idx = 0
    if show_boundary and idx < n_cols:
        with grid[idx]:
            st.image(boundary, use_container_width=True, clamp=True)
            st.markdown('<p class="img-label">Boundary Extraction</p>', unsafe_allow_html=True)
        idx += 1

    if show_overlay and idx < n_cols:
        with grid[idx]:
            st.image(bgr_to_rgb(boundary_overlay), use_container_width=True)
            st.markdown('<p class="img-label">Boundary Overlay (Cyan)</p>', unsafe_allow_html=True)
        idx += 1

    if show_components and idx < n_cols:
        with grid[idx]:
            st.image(bgr_to_rgb(cc_colored), use_container_width=True)
            st.markdown(f'<p class="img-label">Connected Components · {num_objects} objects</p>', unsafe_allow_html=True)
        idx += 1

st.markdown("<br>", unsafe_allow_html=True)

# ─── Download Section ─────────────────────────

st.markdown('<p class="section-header">Export</p>', unsafe_allow_html=True)
dl1, dl2, dl3, dl4 = st.columns(4)

with dl1:
    st.download_button(
        "⬇ Binary Image",
        data=ndarray_to_png_bytes(binary),
        file_name="binary.png",
        mime="image/png",
        use_container_width=True,
    )
with dl2:
    st.download_button(
        f"⬇ {morph_op} Result",
        data=ndarray_to_png_bytes(morph_result),
        file_name=f"{morph_op.lower()}.png",
        mime="image/png",
        use_container_width=True,
    )
with dl3:
    st.download_button(
        "⬇ Boundary",
        data=ndarray_to_png_bytes(boundary),
        file_name="boundary.png",
        mime="image/png",
        use_container_width=True,
    )
with dl4:
    st.download_button(
        "⬇ Components",
        data=ndarray_to_png_bytes(cc_colored),
        file_name="components.png",
        mime="image/png",
        use_container_width=True,
    )

# ─── Footer ───────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; font-family:'Space Mono',monospace; font-size:0.6rem; color:#1e293b; padding: 8px 0;">
    MORPH TOOLKIT · OpenCV + NumPy + Streamlit · No skimage · No JS
</div>
""", unsafe_allow_html=True)
