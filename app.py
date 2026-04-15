"""
app.py
------
Streamlit web application for the AI Music Mixer.
Users upload two songs, click "Generate Mix", and download the result.
"""

import os
import sys
import time
import tempfile
import traceback

import streamlit as st
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from audio_analysis import analyze_song
from transition_generator import generate_candidates
from feature_extraction import extract_all_features
from model import load_model, score_candidates, pick_best_candidate
from mixing import mix_songs, get_mix_duration
from utils import make_output_filename, format_time, label_to_name, validate_audio_file

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Music Mixer",
    page_icon="🎛️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — dark studio aesthetic
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0a0f;
    color: #e0e0e0;
  }

  .main-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.8rem;
    font-weight: 700;
    letter-spacing: -1px;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
  }

  .subtitle {
    font-family: 'Inter', sans-serif;
    font-size: 0.95rem;
    color: #6b7280;
    letter-spacing: 0.05em;
    margin-bottom: 2rem;
  }

  .card {
    background: #13131f;
    border: 1px solid #1e1e2e;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
  }

  .metric-card {
    background: #0f0f1a;
    border: 1px solid #252540;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    text-align: center;
  }

  .metric-label {
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6b7280;
    margin-bottom: 0.3rem;
  }

  .metric-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    color: #a78bfa;
  }

  .status-smooth { color: #34d399; font-weight: 600; }
  .status-okay   { color: #fbbf24; font-weight: 600; }
  .status-bad    { color: #f87171; font-weight: 600; }

  .step-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #6b7280;
    margin-bottom: 0.5rem;
  }

  .divider {
    border: none;
    border-top: 1px solid #1e1e2e;
    margin: 1.5rem 0;
  }

  /* Override Streamlit default button */
  .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #2563eb);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 0.9rem;
    letter-spacing: 0.05em;
    padding: 0.6rem 2rem;
    width: 100%;
    cursor: pointer;
    transition: opacity 0.2s;
  }
  .stButton > button:hover { opacity: 0.85; }

  .stProgress > div > div > div { background: linear-gradient(90deg, #7c3aed, #2563eb); }

  /* File uploader */
  [data-testid="stFileUploader"] {
    border: 1px dashed #2a2a45 !important;
    border-radius: 10px !important;
    background: #0d0d1a !important;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🎛️ AI MUSIC MIXER</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Beat-aligned crossfade mixing powered by machine learning</div>', unsafe_allow_html=True)
st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load ML model (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def get_model():
    try:
        return load_model()
    except FileNotFoundError:
        return None  # Will fall back to heuristic


ml_model = get_model()

if ml_model is None:
    st.warning("⚠️ Pre-trained model not found. Using rule-based heuristic scoring instead.")
else:
    st.success("✅ ML model loaded — RandomForestClassifier (3-class transition scorer)")

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# File uploaders
# ─────────────────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="step-header">🎵 Song A — first track</div>', unsafe_allow_html=True)
    file_a = st.file_uploader("Upload Song A", type=["mp3", "wav"], key="song_a", label_visibility="collapsed")

with col2:
    st.markdown('<div class="step-header">🎶 Song B — second track</div>', unsafe_allow_html=True)
    file_b = st.file_uploader("Upload Song B", type=["mp3", "wav"], key="song_b", label_visibility="collapsed")

# Preview uploaded files
if file_a:
    st.markdown(f"**Song A:** `{file_a.name}` ({file_a.size / 1024:.0f} KB)")
    st.audio(file_a, format="audio/mp3")

if file_b:
    st.markdown(f"**Song B:** `{file_b.name}` ({file_b.size / 1024:.0f} KB)")
    st.audio(file_b, format="audio/mp3")

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Mix button + pipeline
# ─────────────────────────────────────────────────────────────────────────────
if st.button("🎚️  GENERATE MIX", disabled=(file_a is None or file_b is None)):

    if file_a is None or file_b is None:
        st.error("Please upload both Song A and Song B before mixing.")
        st.stop()

    # Write uploaded files to temp directory
    tmp_dir = tempfile.mkdtemp()
    path_a = os.path.join(tmp_dir, file_a.name)
    path_b = os.path.join(tmp_dir, file_b.name)
    output_dir = os.path.join(tmp_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    with open(path_a, "wb") as f:
        f.write(file_a.getbuffer())
    with open(path_b, "wb") as f:
        f.write(file_b.getbuffer())

    # ── Progress tracking ──
    progress = st.progress(0)
    status = st.empty()

    try:
        # ── STEP 1: Validate files ──────────────────────────────────────────
        status.markdown("**Step 1/5:** Validating audio files...")
        validate_audio_file(path_a)
        validate_audio_file(path_b)
        progress.progress(10)
        time.sleep(0.3)

        # ── STEP 2: Analyze both songs ──────────────────────────────────────
        status.markdown("**Step 2/5:** Analyzing Song A...")
        t0 = time.time()
        analysis_a = analyze_song(path_a)
        status.markdown("**Step 2/5:** Analyzing Song B...")
        analysis_b = analyze_song(path_b)
        progress.progress(40)

        # Show analysis summary
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.markdown('<div class="step-header">📊 Audio Analysis Results</div>', unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Song A — BPM</div>
              <div class="metric-value">{analysis_a['bpm']:.1f}</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Song B — BPM</div>
              <div class="metric-value">{analysis_b['bpm']:.1f}</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Song A — Duration</div>
              <div class="metric-value">{format_time(analysis_a['duration'])}</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Song B — Duration</div>
              <div class="metric-value">{format_time(analysis_b['duration'])}</div>
            </div>""", unsafe_allow_html=True)

        # ── STEP 3: Generate candidates ─────────────────────────────────────
        status.markdown("**Step 3/5:** Generating candidate transition points...")
        candidates = generate_candidates(analysis_a, analysis_b, n_candidates=8)
        progress.progress(55)

        # ── STEP 4: Extract features + ML scoring ───────────────────────────
        status.markdown("**Step 4/5:** Scoring transitions with ML model...")
        feature_list = extract_all_features(candidates, analysis_a, analysis_b)
        scored = score_candidates(candidates, feature_list, model=ml_model)
        best = pick_best_candidate(scored)
        progress.progress(70)

        # Show transition selection results
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.markdown('<div class="step-header">🤖 ML Transition Selection</div>', unsafe_allow_html=True)

        label_name = label_to_name(best.get("ml_label", -1))
        label_class = {"Smooth": "status-smooth", "Okay": "status-okay", "Bad": "status-bad"}.get(label_name, "")
        confidence = best.get("ml_confidence", 0) * 100

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">A Exit Point</div>
              <div class="metric-value">{format_time(best['transition_start_a_sec'])}</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">B Entry Point</div>
              <div class="metric-value">{format_time(best['transition_start_b_sec'])}</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">Crossfade Length</div>
              <div class="metric-value">{best['overlap_duration_sec']:.0f}s</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">ML Quality</div>
              <div class="metric-value"><span class="{label_class}">{label_name}</span></div>
              <div style="font-size:0.75rem;color:#6b7280;">{confidence:.0f}% confidence</div>
            </div>""", unsafe_allow_html=True)

        # Show all candidates in an expandable table
        with st.expander("📋 View all candidate transitions"):
            import pandas as pd
            rows = []
            for c, f in zip(scored, feature_list):
                rows.append({
                    "Exit A": format_time(c["transition_start_a_sec"]),
                    "Entry B": format_time(c["transition_start_b_sec"]),
                    "Crossfade": f"{c['overlap_duration_sec']:.0f}s",
                    "BPM Diff": f"{f['bpm_diff_abs']:.1f}",
                    "Beat Error (ms)": f"{f['beat_align_error_ms']:.0f}",
                    "Chroma Sim": f"{f['chroma_similarity']:.2f}",
                    "ML Score": f"{c.get('ml_score', 0):.2f}",
                    "Label": label_to_name(c.get("ml_label", -1)),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        # ── STEP 5: Mix songs ───────────────────────────────────────────────
        status.markdown("**Step 5/5:** Applying beat-aligned crossfade mix...")
        out_filename = make_output_filename(path_a, path_b)
        output_path = os.path.join(output_dir, out_filename)

        mix_songs(
            file_a=path_a,
            file_b=path_b,
            transition_start_a_sec=best["transition_start_a_sec"],
            transition_start_b_sec=best["transition_start_b_sec"],
            overlap_duration_sec=best["overlap_duration_sec"],
            output_path=output_path,
        )
        progress.progress(100)
        mix_duration = get_mix_duration(output_path)

        # ── RESULT ──────────────────────────────────────────────────────────
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.success(f"✅ Mix complete! Duration: {format_time(mix_duration)}")
        st.markdown('<div class="step-header">🎧 Your Mix</div>', unsafe_allow_html=True)

        with open(output_path, "rb") as f:
            mix_bytes = f.read()

        st.audio(mix_bytes, format="audio/wav")

        st.download_button(
            label="⬇️  Download Mix (.wav)",
            data=mix_bytes,
            file_name=out_filename,
            mime="audio/wav",
        )

        status.markdown("✨ **Done!** Your AI-generated mix is ready.")

    except Exception as e:
        progress.empty()
        st.error(f"❌ Error during mixing: {e}")
        with st.expander("Full error traceback"):
            st.code(traceback.format_exc())

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown("""
<div style="font-size:0.75rem; color:#374151; text-align:center; font-family:'Space Mono',monospace;">
  AI MUSIC MIXER · Rule-Based Audio Analysis + RandomForest ML ·
  librosa · scikit-learn · pydub
</div>
""", unsafe_allow_html=True)
