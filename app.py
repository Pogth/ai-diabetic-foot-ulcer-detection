# app.py
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import plotly.graph_objects as go
import plotly.express as px
import time
from datetime import datetime

# =====================================================
# CONFIG
# =====================================================
st.set_page_config(
    page_title="AI Diabetic Foot Ulcer Detection Platform",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# SESSION STATE
# =====================================================
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

if "result" not in st.session_state:
    st.session_state.result = None

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

# =====================================================
# THEME TOGGLE
# =====================================================
def toggle_theme():
    st.session_state.theme = (
        "light" if st.session_state.theme == "dark" else "dark"
    )

# =====================================================
# COLORS
# =====================================================
def theme():
    dark = st.session_state.theme == "dark"

    if dark:
        return {
            "bg": "#0b0b0d",
            "card": "#151518",
            "text": "#ffffff",
            "muted": "#9ca3af",
            "border": "#27272a",
            "accent": "#3b82f6",
            "accent2": "#60a5fa",
            "shadow": "0 10px 30px rgba(0,0,0,0.35)"
        }
    else:
        return {
            "bg": "#f8fafc",
            "card": "#ffffff",
            "text": "#111827",
            "muted": "#6b7280",
            "border": "#e5e7eb",
            "accent": "#2563eb",
            "accent2": "#60a5fa",
            "shadow": "0 10px 24px rgba(0,0,0,0.08)"
        }

C = theme()

# =====================================================
# CSS
# =====================================================
st.markdown(
f"""
<style>
html {{
    scroll-behavior:smooth;
}}

.stApp {{
    background:{C['bg']};
}}

.block-container {{
    padding-top:1rem;
    max-width:1400px;
}}

header {{
    visibility:hidden;
}}

#MainMenu {{
    visibility:hidden;
}}

footer {{
    visibility:hidden;
}}

h1,h2,h3,h4,h5,h6,p,span,label {{
    color:{C['text']} !important;
}}

a {{
    text-decoration:none !important;
}}

.topnav {{
    position:sticky;
    top:0;
    z-index:999;
    backdrop-filter: blur(10px);
    background: rgba(20,20,20,0.55);
    border:1px solid {C['border']};
    border-radius:18px;
    padding:14px 20px;
    margin-bottom:18px;
}}

.brand {{
    font-size:22px;
    font-weight:700;
}}

.card {{
    background:{C['card']};
    border:1px solid {C['border']};
    border-radius:22px;
    padding:24px;
    box-shadow:{C['shadow']};
}}

.hero {{
    padding:40px 0 20px 0;
}}

.sub {{
    color:{C['muted']} !important;
}}

.metric {{
    text-align:center;
    padding:20px;
    border-radius:18px;
    background:{C['card']};
    border:1px solid {C['border']};
    box-shadow:{C['shadow']};
}}

.metric-num {{
    font-size:30px;
    font-weight:700;
    color:{C['accent']};
}}

.metric-lbl {{
    color:{C['muted']};
    font-size:14px;
}}

.badge-good {{
    display:inline-block;
    padding:7px 14px;
    border-radius:999px;
    background:#16a34a;
    color:white !important;
}}

.badge-bad {{
    display:inline-block;
    padding:7px 14px;
    border-radius:999px;
    background:#dc2626;
    color:white !important;
}}

.stButton>button {{
    border:none;
    border-radius:14px;
    padding:0.65rem 1rem;
    font-weight:600;
    background:linear-gradient(90deg,{C['accent']},{C['accent2']});
    color:white;
}}

.stButton>button:hover {{
    transform:translateY(-1px);
    transition:0.2s;
}}

hr {{
    border:0;
    border-top:1px solid {C['border']};
    margin:2rem 0;
}}

.section-space {{
    margin-top:18px;
}}

.footer {{
    text-align:center;
    color:{C['muted']};
    padding:40px 0 20px 0;
    font-size:14px;
}}
</style>
""",
unsafe_allow_html=True
)

# =====================================================
# MODEL
# =====================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("dfu_model.keras")

try:
    model = load_model()
    MODEL_OK = True
except Exception as e:
    MODEL_OK = False
    MODEL_ERROR = str(e)

# =====================================================
# HELPERS
# =====================================================
def preprocess(img):
    img = img.convert("RGB")
    img = img.resize((224, 224))
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def parse_output(pred):
    arr = np.array(pred).flatten()

    if len(arr) == 1:
        ulcer = float(arr[0])
    elif len(arr) == 2:
        ulcer = float(arr[1])
    else:
        raise ValueError("Unsupported model output shape")

    ulcer = max(0.0, min(1.0, ulcer))
    healthy = 1 - ulcer

    label = "Ulcer Detected" if ulcer >= 0.5 else "Healthy Skin"
    conf = ulcer if label == "Ulcer Detected" else healthy

    return healthy, ulcer, label, conf

def predict(img):
    start = time.time()
    x = preprocess(img)
    pred = model.predict(x, verbose=0)
    healthy, ulcer, label, conf = parse_output(pred)
    elapsed = round(time.time() - start, 3)

    return {
        "healthy": healthy,
        "ulcer": ulcer,
        "label": label,
        "confidence": conf,
        "time": elapsed,
        "timestamp": datetime.now().strftime("%d %b %Y • %I:%M %p")
    }

def reset_uploader():
    st.session_state.uploader_key += 1
    st.session_state.result = None

# =====================================================
# NAVBAR
# =====================================================
st.markdown(
"""
<div class="topnav">
<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
<div class="brand">🩺 DFU AI Platform</div>
<div style="display:flex;gap:18px;flex-wrap:wrap;">
<a href="#home">Home</a>
<a href="#scanner">Scanner</a>
<a href="#analytics">Analytics</a>
<a href="#model">Model</a>
<a href="#about">About</a>
<a href="#contact">Contact</a>
</div>
</div>
</div>
""",
unsafe_allow_html=True
)

c1, c2 = st.columns([6,1])
with c2:
    st.button(
        "🌙 / ☀️",
        use_container_width=True,
        on_click=toggle_theme
    )

# =====================================================
# HOME
# =====================================================
st.markdown('<div id="home"></div>', unsafe_allow_html=True)

st.markdown('<div class="hero">', unsafe_allow_html=True)
st.title("AI Diabetic Foot Ulcer Detection Platform")
st.markdown(
'<p class="sub">Luxury-grade medical AI interface for diabetic foot ulcer image screening.</p>',
unsafe_allow_html=True
)
st.markdown('</div>', unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown(
    """
    <div class="metric">
    <div class="metric-num">224×224</div>
    <div class="metric-lbl">Input Size</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(
    """
    <div class="metric">
    <div class="metric-num">2 Classes</div>
    <div class="metric-lbl">Healthy / Ulcer</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(
    """
    <div class="metric">
    <div class="metric-num">Fast AI</div>
    <div class="metric-lbl">Realtime Prediction</div>
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# SCANNER
# =====================================================
st.markdown('<div id="scanner" class="section-space"></div>', unsafe_allow_html=True)
st.header("Scan Image")

if not MODEL_OK:
    st.error("Model could not load.")
    st.code(MODEL_ERROR)
else:
    file = st.file_uploader(
        "Upload JPG / PNG",
        type=["jpg", "jpeg", "png"],
        key=f"up_{st.session_state.uploader_key}"
    )

    if file:
        try:
            img = Image.open(file)
            col1, col2 = st.columns([1,1])

            with col1:
                st.image(img, use_container_width=True)

            with col2:
                p1, p2 = st.columns(2)

                with p1:
                    run = st.button("Predict", use_container_width=True)

                with p2:
                    rst = st.button("Reset", use_container_width=True)

                if rst:
                    reset_uploader()
                    st.rerun()

                if run:
                    with st.spinner("Analyzing image..."):
                        st.session_state.result = predict(img)

                if st.session_state.result:
                    r = st.session_state.result

                    st.markdown('<div class="card">', unsafe_allow_html=True)

                    if r["label"] == "Healthy Skin":
                        st.success("Healthy Skin")
                        st.markdown(
                            '<span class="badge-good">Low Risk</span>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.warning("Ulcer Detected")
                        st.markdown(
                            '<span class="badge-bad">High Risk</span>',
                            unsafe_allow_html=True
                        )

                    st.metric(
                        "Confidence",
                        f"{round(r['confidence']*100,2)}%"
                    )

                    st.progress(float(r["confidence"]))
                    st.caption(r["timestamp"])
                    st.caption(f"Processing Time: {r['time']} sec")

                    st.markdown("</div>", unsafe_allow_html=True)

        except UnidentifiedImageError:
            st.error("Invalid image.")

# =====================================================
# ANALYTICS
# =====================================================
st.markdown('<div id="analytics" class="section-space"></div>', unsafe_allow_html=True)
st.header("Analytics")

if st.session_state.result is None:
    st.info("Run a scan first.")
else:
    r = st.session_state.result

    g1, g2 = st.columns(2)

    with g1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(r["confidence"] * 100, 2),
            title={"text": "Confidence"},
            gauge={
                "axis": {"range": [0,100]},
                "bar": {"color": "#3b82f6"}
            }
        ))
        gauge.update_layout(height=330)
        st.plotly_chart(gauge, use_container_width=True)

    with g2:
        df = pd.DataFrame({
            "Class": ["Healthy", "Ulcer"],
            "Probability": [
                round(r["healthy"]*100,2),
                round(r["ulcer"]*100,2)
            ]
        })

        fig = px.pie(
            df,
            names="Class",
            values="Probability",
            hole=0.58
        )
        fig.update_layout(height=330)
        st.plotly_chart(fig, use_container_width=True)

# =====================================================
# MODEL
# =====================================================
st.markdown('<div id="model" class="section-space"></div>', unsafe_allow_html=True)
st.header("Model Information")

st.markdown(
"""
<div class="card">
<ul>
<li>TensorFlow / Keras backend</li>
<li>EfficientNetB0 compatible workflow</li>
<li>Binary medical image classifier</li>
<li>Cached loading for fast startup</li>
<li>Auto-detects sigmoid or 2-output softmax</li>
</ul>
</div>
""",
unsafe_allow_html=True
)

# =====================================================
# ABOUT
# =====================================================
st.markdown('<div id="about" class="section-space"></div>', unsafe_allow_html=True)
st.header("About")

st.markdown(
"""
<div class="card">
<h4>Why it Matters</h4>
Diabetic foot ulcers are serious complications that may lead to infection or amputation if untreated.

<h4>Purpose</h4>
This AI system assists with early image-based screening and awareness.

<h4>Disclaimer</h4>
Educational project only. Not a substitute for professional diagnosis.
</div>
""",
unsafe_allow_html=True
)

# =====================================================
# CONTACT
# =====================================================
st.markdown('<div id="contact" class="section-space"></div>', unsafe_allow_html=True)
st.header("Contact")

st.markdown(
"""
<div class="card">
Built by Parth Sharma<br><br>
GitHub: https://github.com/Pogth<br>
LinkedIn: https://www.linkedin.com/in/pogth/
</div>
""",
unsafe_allow_html=True
)

# =====================================================
# FOOTER
# =====================================================
st.markdown(
"""
<div class="footer">
AI Diabetic Foot Ulcer Detection Platform • Streamlit • TensorFlow
</div>
""",
unsafe_allow_html=True
)