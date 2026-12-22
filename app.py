# """
# TomatoCare AI — Tomato Leaf Disease Detection Web Application
# =============================================================
# A modern, responsive agricultural AI dashboard built with Streamlit,
# TensorFlow/Keras, OpenCV, Pillow, NumPy, Pandas, and Matplotlib.

# Run locally on Windows:
#     streamlit run app.py

# Access from Android mobile on the same Wi-Fi:
#     streamlit run app.py --server.address 0.0.0.0 --server.port 8501
# """

# import hashlib
# from pathlib import Path
# from typing import Dict, List

# import matplotlib.pyplot as plt
# import pandas as pd
# import streamlit as st

# from disease_info import DISEASE_INFO, format_class_name, get_disease_details
# from utils.history_utils import (
#     HISTORY_FILE,
#     clear_prediction_history,
#     get_history_summary,
#     load_prediction_history,
#     save_prediction_record,
# )
# from utils.image_utils import (
#     CV2_AVAILABLE,
#     TARGET_IMAGE_SIZE,
#     analyze_image_quality,
#     create_preprocessed_preview,
#     validate_and_load_image,
# )
# from utils.model_utils import (
#     MODEL_DIR,
#     NOTEBOOK_REFERENCE,
#     get_model_status,
#     load_keras_model,
#     predict_disease,
# )

# # ---------------------------------------------------------------------------
# # Page Configuration (must be the first Streamlit command)
# # ---------------------------------------------------------------------------
# st.set_page_config(
#     page_title="TomatoCare AI — Leaf Disease Detection",
#     page_icon="🌿",
#     layout="wide",
#     initial_sidebar_state="collapsed",
# )

# PROJECT_ROOT = Path(__file__).resolve().parent
# ASSETS_DIR = PROJECT_ROOT / "assets"
# STYLE_PATH = ASSETS_DIR / "style.css"
# CURVES_PATH = MODEL_DIR / "training_curves.png"

# NAV_PAGES = [
#     "🏠 Home",
#     "🔬 Disease Detection",
#     "📚 Disease Info",
#     "🕒 History",
#     "ℹ️ About",
# ]


# # ---------------------------------------------------------------------------
# # Styling & Cached Model Loading
# # ---------------------------------------------------------------------------
# def load_css() -> None:
#     """Inject custom green-and-white responsive stylesheet."""
#     if STYLE_PATH.is_file():
#         css = STYLE_PATH.read_text(encoding="utf-8")
#         st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# @st.cache_resource(show_spinner="Loading trained TomatoCare AI model (one-time)...")
# def get_cached_model(model_path: str):
#     """
#     Cache the loaded Keras model across all reruns and predictions.
#     The model is loaded ONCE instead of on every prediction.
#     """
#     return load_keras_model(model_path)


# def navigate_to(page_name: str) -> None:
#     """Switch the active navigation tab safely (applied before widget creation)."""
#     st.session_state["pending_nav"] = page_name
#     st.rerun()


# def category_badge_class(category: str) -> str:
#     """Map disease category to CSS badge class."""
#     mapping = {
#         "Healthy": "tc-badge-healthy",
#         "Bacterial": "tc-badge-bacterial",
#         "Fungal": "tc-badge-fungal",
#         "Viral": "tc-badge-viral",
#         "Pest": "tc-badge-pest",
#     }
#     return mapping.get(category, "tc-badge-fungal")


# def severity_badge_class(severity: str) -> str:
#     """Map severity level to CSS badge class."""
#     mapping = {
#         "Low": "tc-badge-low",
#         "Medium": "tc-badge-medium",
#         "High": "tc-badge-high",
#     }
#     return mapping.get(severity, "tc-badge-medium")


# def render_html(html: str) -> None:
#     """Render HTML cleanly without CommonMark treating indented lines as code blocks."""
#     cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
#     st.markdown(cleaned, unsafe_allow_html=True)


# def render_topbar(status: Dict) -> None:
#     """Render the branded TomatoCare AI header bar with live model status."""
#     if status["ready_for_prediction"]:
#         pill_html = (
#             f'<span class="tc-status-pill tc-status-ready">'
#             f'● Model Ready · {status["model_filename"]}</span>'
#         )
#     elif status["model_found"] and not status["tf_available"]:
#         pill_html = (
#             '<span class="tc-status-pill tc-status-pending">'
#             '▲ Model Found · TensorFlow Needed</span>'
#         )
#     else:
#         pill_html = (
#             '<span class="tc-status-pill tc-status-pending">'
#             '○ Training Model Not Found</span>'
#         )

#     render_html(
#         f"""
#         <div class="tc-topbar">
#             <div class="tc-brand">
#                 <div class="tc-brand-icon">🌿</div>
#                 <div>
#                     <div class="tc-brand-title">TomatoCare <span class="tc-brand-ai">AI</span></div>
#                     <div class="tc-brand-sub">Deep Learning Tomato Leaf Disease Detection</div>
#                 </div>
#             </div>
#             <div>{pill_html}</div>
#         </div>
#         """
#     )


# def render_footer() -> None:
#     """Render clean footer with educational disclaimer."""
#     render_html(
#         """
#         <div class="tc-footer">
#             <strong>TomatoCare AI</strong> · Built with Python, Streamlit, TensorFlow/Keras, OpenCV &amp; Pillow.<br>
#             <span>College AI Project · Predictions are advisory and should be verified by an agricultural expert for critical crop decisions.</span>
#         </div>
#         """
#     )


# # ---------------------------------------------------------------------------
# # Visualization Helpers (Matplotlib)
# # ---------------------------------------------------------------------------
# def plot_prediction_probabilities(all_predictions: List[Dict]) -> plt.Figure:
#     """Create a clean horizontal probability bar chart for all model classes."""
#     sorted_preds = list(reversed(all_predictions))
#     labels = [p["display_name"] for p in sorted_preds]
#     values = [p["confidence_pct"] for p in sorted_preds]

#     colors = ["#bbf7d0"] * len(values)
#     if colors:
#         colors[-1] = "#16a34a"  # Highlight top predicted class

#     fig, ax = plt.subplots(figsize=(7.5, max(3.6, len(labels) * 0.42)))
#     fig.patch.set_facecolor("#ffffff")
#     ax.set_facecolor("#ffffff")

#     bars = ax.barh(labels, values, color=colors, edgecolor="#86efac", height=0.66)
#     ax.set_xlim(0, 108)
#     ax.set_xlabel("Model Confidence (%)", fontsize=10, fontweight="bold", color="#14532d")
#     ax.set_title("Confidence Across All Supported Classes", fontsize=12, fontweight="bold", color="#14532d", pad=10)
#     ax.grid(axis="x", linestyle="--", alpha=0.35, color="#86efac")
#     ax.set_axisbelow(True)

#     for spine in ("top", "right"):
#         ax.spines[spine].set_visible(False)
#     ax.spines["left"].set_color("#d8eadc")
#     ax.spines["bottom"].set_color("#d8eadc")

#     for bar, val in zip(bars, values):
#         ax.text(
#             val + 1.2,
#             bar.get_y() + bar.get_height() / 2,
#             f"{val:.1f}%",
#             va="center",
#             fontsize=8.5,
#             fontweight="bold" if val == max(values) else "normal",
#             color="#14532d",
#         )

#     ax.tick_params(axis="y", labelsize=9, colors="#16281c")
#     ax.tick_params(axis="x", labelsize=8.5, colors="#4b6352")
#     plt.tight_layout()
#     return fig


# def plot_history_distribution(df: pd.DataFrame) -> plt.Figure:
#     """Create a horizontal bar chart showing prediction counts by class."""
#     counts = df["prediction"].value_counts().sort_values(ascending=True)
#     fig, ax = plt.subplots(figsize=(7.5, max(2.8, len(counts) * 0.5)))
#     fig.patch.set_facecolor("#ffffff")
#     ax.set_facecolor("#ffffff")

#     bars = ax.barh(counts.index, counts.values, color="#16a34a", height=0.6)
#     ax.set_xlabel("Number of Scans", fontsize=10, fontweight="bold", color="#14532d")
#     ax.set_title("Scans by Predicted Condition", fontsize=12, fontweight="bold", color="#14532d", pad=10)
#     ax.grid(axis="x", linestyle="--", alpha=0.35, color="#86efac")
#     ax.set_axisbelow(True)

#     for spine in ("top", "right"):
#         ax.spines[spine].set_visible(False)
#     ax.spines["left"].set_color("#d8eadc")
#     ax.spines["bottom"].set_color("#d8eadc")

#     max_val = int(counts.max()) if not counts.empty else 1
#     ax.set_xlim(0, max_val + max(1, max_val * 0.18))
#     for bar, val in zip(bars, counts.values):
#         ax.text(
#             val + 0.08,
#             bar.get_y() + bar.get_height() / 2,
#             str(int(val)),
#             va="center",
#             fontsize=9,
#             fontweight="bold",
#             color="#14532d",
#         )

#     plt.tight_layout()
#     return fig


# # ---------------------------------------------------------------------------
# # Page 1: Home Page
# # ---------------------------------------------------------------------------
# def page_home(status: Dict) -> None:
#     num_classes = len(status["class_names"])
#     ref_acc = f'{NOTEBOOK_REFERENCE["final_eval_val_accuracy_epoch5"] * 100:.1f}%*'
#     live_status_label = "Active" if status["ready_for_prediction"] else "Setup Needed"

#     render_html(
#         f"""
#         <div class="tc-hero">
#             <div class="tc-hero-badge">🌱 Smart Agriculture · Deep Learning Powered</div>
#             <h1>Protect Your Tomato Crop<br>with Early Leaf Disease Detection</h1>
#             <p>
#                 TomatoCare AI analyzes tomato leaf photographs using a DenseNet121
#                 deep learning pipeline to identify common bacterial, fungal, viral,
#                 and pest-related diseases — delivering instant confidence scores and
#                 actionable care guidance right from your laptop or Android phone.
#             </p>
#             <div class="tc-hero-stats">
#                 <div class="tc-hero-stat">
#                     <div class="tc-hero-stat-value">{num_classes} Classes</div>
#                     <div class="tc-hero-stat-label">9 diseases + healthy leaf</div>
#                 </div>
#                 <div class="tc-hero-stat">
#                     <div class="tc-hero-stat-value">DenseNet121</div>
#                     <div class="tc-hero-stat-label">Transfer learning CNN</div>
#                 </div>
#                 <div class="tc-hero-stat">
#                     <div class="tc-hero-stat-value">{ref_acc}</div>
#                     <div class="tc-hero-stat-label">Ref. notebook val accuracy</div>
#                 </div>
#                 <div class="tc-hero-stat">
#                     <div class="tc-hero-stat-value">{live_status_label}</div>
#                     <div class="tc-hero-stat-label">Local trained model status</div>
#                 </div>
#             </div>
#         </div>
#         """
#     )

#     cta1, cta2, cta3 = st.columns([1.4, 1.2, 2.4])
#     with cta1:
#         if st.button("🔬 Start Disease Detection", type="primary", use_container_width=True):
#             navigate_to("🔬 Disease Detection")
#     with cta2:
#         if st.button("📚 Explore Disease Guide", type="secondary", use_container_width=True):
#             navigate_to("📚 Disease Info")

#     st.caption(
#         "*Reference notebook metric recorded inside `tomato-leaf-disease-94-accuracy.ipynb` "
#         "(94.00% evaluated val accuracy at Epoch 5 on 1,000 validation images). "
#         "It is NOT a live measurement until your own trained model is placed in `model/`."
#     )

#     if not status["ready_for_prediction"]:
#         render_html(
#             """
#             <div class="tc-callout tc-callout-warn">
#                 <h4>⚠️ Trained Model Not Loaded Yet</h4>
#                 <p>
#                     Your project folder includes the training notebook (<code>tomato-leaf-disease-94-accuracy.ipynb</code>),
#                     but no saved model file (<code>.keras</code> or <code>.h5</code>) exists in <code>model/</code> yet.
#                     To enable real AI predictions, train the model with <code>python train.py</code> (or export it from Kaggle)
#                     and place it inside <code>model/</code>. TomatoCare AI will <strong>never</strong> show fake or random predictions.
#                 </p>
#             </div>
#             """
#         )

#     st.markdown('<div class="tc-section-title">How TomatoCare AI Works</div>', unsafe_allow_html=True)
#     st.markdown(
#         '<div class="tc-section-sub">Four simple steps from a leaf photo to clear crop care guidance.</div>',
#         unsafe_allow_html=True,
#     )

#     steps = st.columns(4)
#     step_data = [
#         ("1", "📸", "Upload Leaf Photo", "Take or upload a clear JPG, JPEG, or PNG image of a single tomato leaf in natural light."),
#         ("2", "⚙️", "Image Preprocessing", "The app validates the photo, converts to RGB, resizes to 256×256 px, and scales pixels to [0, 1]."),
#         ("3", "🧠", "Deep Learning Inference", "The trained DenseNet121 neural network evaluates visual leaf patterns across all 10 classes."),
#         ("4", "📋", "Results & Care Plan", "View the predicted disease, exact confidence percentages, symptoms, causes, and prevention tips."),
#     ]
#     for col, (num, icon, title, desc) in zip(steps, step_data):
#         with col:
#             render_html(
#                 f"""
#                 <div class="tc-card">
#                     <div class="tc-step-num">{num}</div>
#                     <div class="tc-card-icon">{icon}</div>
#                     <h3>{title}</h3>
#                     <p>{desc}</p>
#                 </div>
#                 """
#             )

#     st.markdown('<div class="tc-section-title">Key Features</div>', unsafe_allow_html=True)
#     st.markdown(
#         '<div class="tc-section-sub">Built for accuracy, clarity, and mobile usability in college demos and field use.</div>',
#         unsafe_allow_html=True,
#     )

#     feat_cols = st.columns(3)
#     features = [
#         ("🎯", "Honest Real Inference", "Runs your actual TensorFlow/Keras model with cached single-load execution. Zero fabricated predictions."),
#         ("📱", "Mobile-Responsive UI", "Clean green-and-white cards designed to adapt smoothly across Windows laptops, tablets, and Android phones."),
#         ("🕒", "Local History Tracking", "Automatically logs real predictions with filename, class, confidence, and timestamp to local CSV storage."),
#     ]
#     for col, (icon, title, desc) in zip(feat_cols, features):
#         with col:
#             render_html(
#                 f"""
#                 <div class="tc-card">
#                     <div class="tc-card-icon">{icon}</div>
#                     <h3>{title}</h3>
#                     <p>{desc}</p>
#                 </div>
#                 """
#             )


# # ---------------------------------------------------------------------------
# # Page 2: AI Disease Detection
# # ---------------------------------------------------------------------------
# def page_detection(status: Dict) -> None:
#     st.markdown('<div class="tc-section-title">🔬 AI Disease Detection</div>', unsafe_allow_html=True)
#     st.markdown(
#         '<div class="tc-section-sub">'
#         "Upload a clear photo of a tomato leaf (JPG, JPEG, or PNG). "
#         "For best results, place one leaf on a plain background in good daylight."
#         "</div>",
#         unsafe_allow_html=True,
#     )

#     # Clear notice if real model is not ready
#     if not status["ready_for_prediction"]:
#         if not status["model_found"]:
#             render_html(
#                 """
#                 <div class="tc-callout tc-callout-warn">
#                     <h4>⚠️ Real Model Not Available Yet — Prediction Disabled</h4>
#                     <p>
#                         No trained model file (<code>.keras</code> / <code>.h5</code>) was found in the <code>model/</code> folder.
#                         You can still upload an image below to test <strong>file validation, EXIF auto-rotation, 256×256 preprocessing preview,
#                         and OpenCV photo quality checks</strong>, but disease classification will remain disabled until you add a trained model.
#                     </p>
#                     <ul>
#                         <li><strong>Train locally:</strong> Place the dataset in <code>data/train/</code> &amp; <code>data/val/</code> and run <code>python train.py</code>.</li>
#                         <li><strong>Or export from Kaggle:</strong> Add <code>model.save("tomato_model.keras")</code> to your notebook and copy it into <code>model/</code>.</li>
#                     </ul>
#                 </div>
#                 """
#             )
#         elif not status["tf_available"]:
#             render_html(
#                 f"""
#                 <div class="tc-callout tc-callout-warn">
#                     <h4>⚠️ TensorFlow Is Not Available in This Python Environment</h4>
#                     <p>
#                         A model file (<code>{status['model_filename']}</code>) was detected, but TensorFlow could not be imported:
#                         <code>{status['tf_info']}</code>
#                     </p>
#                     <p>Install TensorFlow in a supported Python environment (Python 3.10–3.12 recommended) and restart the app.</p>
#                 </div>
#                 """
#             )

#     uploaded_file = st.file_uploader(
#         "Upload a tomato leaf image (JPG, JPEG, PNG)",
#         type=["jpg", "jpeg", "png"],
#         help="Maximum file size: 15 MB. Clear close-up photos of a single leaf work best.",
#     )

#     if uploaded_file is None:
#         render_html(
#             """
#             <div class="tc-card" style="text-align:center; padding: 2rem;">
#                 <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🍃</div>
#                 <h3>Ready to Scan a Tomato Leaf</h3>
#                 <p>Click <strong>Browse files</strong> above or drag &amp; drop a tomato leaf photo from your computer or phone camera.</p>
#             </div>
#             """
#         )
#         return

#     # Validate & safely load the uploaded image
#     try:
#         pil_image, meta = validate_and_load_image(uploaded_file)
#     except ValueError as err:
#         st.error(f"❌ Invalid Image: {err}")
#         return
#     except Exception as exc:
#         st.error(f"❌ Unexpected error while reading the image: {exc}")
#         return

#     # Compute unique image hash so reruns don't duplicate history records
#     img_bytes = uploaded_file.getvalue()
#     image_hash = hashlib.sha256(img_bytes).hexdigest()[:16]

#     quality = analyze_image_quality(pil_image)
#     preview_256 = create_preprocessed_preview(pil_image)

#     left_col, right_col = st.columns([1.0, 1.15], gap="large")

#     with left_col:
#         st.markdown("#### Uploaded Image")
#         st.image(pil_image, caption=f"{meta['filename']} ({meta['width']}×{meta['height']} px · {meta['size_kb']} KB)", use_container_width=True)

#         with st.expander("🔍 View Preprocessed Model Input (256×256 RGB) & Quality Check"):
#             q1, q2 = st.columns([1, 1.3])
#             with q1:
#                 st.image(preview_256, caption="Resized 256×256 RGB", use_container_width=True)
#             with q2:
#                 st.markdown(f"**Format:** {meta['format']} (original mode: `{meta['original_mode']}`)")
#                 st.markdown(f"**Brightness:** `{quality['brightness']}` / 255")
#                 if CV2_AVAILABLE:
#                     st.markdown(f"**Sharpness (Laplacian):** `{quality['sharpness']}`")
#                 st.markdown(f"**Green Foliage Area:** `{quality['green_ratio_pct']}%`")
#                 st.markdown(f"**Normalization:** `pixel / 255.0` → `[0.0, 1.0]`")

#             for warning_msg in quality["warnings"]:
#                 st.warning(f"📷 Photo Tip: {warning_msg}")

#     with right_col:
#         st.markdown("#### Analysis Result")

#         if not status["ready_for_prediction"]:
#             st.info(
#                 "✅ Image uploaded and validated successfully! Preprocessing and quality checks are complete.\n\n"
#                 "🔒 **AI Disease Prediction is paused** because no trained model is currently loaded in `model/`. "
#                 "Once you place your trained `.keras` or `.h5` file in `model/` and refresh, clicking **Analyze Leaf** "
#                 "will run the real DenseNet121 model on this image."
#             )
#             return

#         # Button to trigger real inference (or auto-run after upload? Button gives crisp control)
#         analyze_clicked = st.button("🧠 Analyze Leaf with AI", type="primary", use_container_width=True)

#         # Keep last prediction for the same image in session_state
#         cache_key = f"pred_{image_hash}"
#         if analyze_clicked:
#             try:
#                 model = get_cached_model(status["model_path"])
#                 with st.spinner("Running Deep Learning inference..."):
#                     result = predict_disease(model, pil_image, status["class_names"])
#                 st.session_state[cache_key] = result

#                 # Save real prediction once per analysis click
#                 save_prediction_record(
#                     image_name=meta["filename"],
#                     prediction=result["display_name"],
#                     raw_class=result["raw_class"],
#                     confidence_pct=result["confidence_pct"],
#                     model_file=status["model_filename"],
#                 )
#                 st.toast("Prediction saved to local history!", icon="✅")
#             except ValueError as err:
#                 st.error(f"❌ Prediction Error: {err}")
#                 return
#             except Exception as exc:
#                 st.error(f"❌ Failed to run model prediction: {exc}")
#                 return

#         if cache_key not in st.session_state:
#             render_html(
#                 """
#                 <div class="tc-card">
#                     <h3>Ready to Analyze</h3>
#                     <p>Click <strong>Analyze Leaf with AI</strong> above to run the loaded model on this tomato leaf image.</p>
#                 </div>
#                 """
#             )
#             return

#         result = st.session_state[cache_key]
#         details = get_disease_details(result["raw_class"])
#         is_healthy = "healthy" in result["raw_class"].lower()
#         is_high = details.get("severity") == "High" and not is_healthy

#         card_class = "tc-result-healthy" if is_healthy else ("tc-result-severe" if is_high else "tc-result-disease")
#         cat_cls = category_badge_class(details["category"])
#         sev_cls = severity_badge_class(details["severity"])

#         render_html(
#             f"""
#             <div class="tc-result-card {card_class}">
#                 <div class="tc-result-label">Predicted Condition</div>
#                 <div class="tc-result-title">{result['display_name']}</div>
#                 <div style="margin: 0.45rem 0 0.65rem 0;">
#                     <span class="tc-badge {cat_cls}">{details['category']}</span>
#                     <span class="tc-badge {sev_cls}">Severity: {details['severity']}</span>
#                 </div>
#                 <div class="tc-result-conf">Confidence: {result['confidence_pct']:.2f}%</div>
#                 <div style="font-size:0.82rem; color:#4b6352; margin-top:0.35rem;">
#                     Model: <code>{status['model_filename']}</code> · Input: {result['input_size'][0]}×{result['input_size'][1]} RGB
#                 </div>
#             </div>
#             """
#         )

#         # Progress bar for visual confidence indicator
#         st.progress(min(max(result["confidence_pct"] / 100.0, 0.0), 1.0))

#         if result["confidence_pct"] < 60.0:
#             st.warning(
#                 "⚠️ Low confidence prediction. Try uploading a sharper, closer photo of a single leaf "
#                 "in natural daylight, or verify the plant visually with an agricultural expert."
#             )

#         st.markdown("##### Top 3 Predictions")
#         top_cols = st.columns(3)
#         for col, item in zip(top_cols, result["top_3"]):
#             with col:
#                 render_html(
#                     f"""
#                     <div class="tc-kpi" style="padding:0.75rem 0.6rem;">
#                         <div class="tc-kpi-val" style="font-size:1.15rem;">{item['confidence_pct']:.1f}%</div>
#                         <div class="tc-kpi-label" style="font-size:0.74rem;">{item['display_name']}</div>
#                     </div>
#                     """
#                 )

#     # Full probability chart & disease care guidance below the fold
#     cache_key = f"pred_{image_hash}"
#     if status["ready_for_prediction"] and cache_key in st.session_state:
#         result = st.session_state[cache_key]
#         details = get_disease_details(result["raw_class"])

#         st.markdown("---")
#         tab_chart, tab_care = st.tabs(["📊 Class Probabilities", "🩺 Symptoms, Causes & Care"])

#         with tab_chart:
#             fig = plot_prediction_probabilities(result["all_predictions"])
#             st.pyplot(fig, use_container_width=True)
#             plt.close(fig)

#             with st.expander("View Raw Prediction Table"):
#                 df_probs = pd.DataFrame(result["all_predictions"])[
#                     ["display_name", "raw_class", "confidence_pct"]
#                 ]
#                 df_probs.columns = ["Disease Name", "Model Label", "Confidence (%)"]
#                 st.dataframe(df_probs, use_container_width=True, hide_index=True)

#         with tab_care:
#             st.markdown(f"**Pathogen / Scientific Name:** *{details['scientific_name']}*")
#             st.write(details["summary"])

#             c1, c2 = st.columns(2)
#             with c1:
#                 items_sym = "".join(f"<li>{s}</li>" for s in details["symptoms"])
#                 st.markdown(
#                     f'<div class="tc-info-box"><h4>🔍 Symptoms</h4><ul>{items_sym}</ul></div>',
#                     unsafe_allow_html=True,
#                 )
#                 items_prev = "".join(f"<li>{p}</li>" for p in details["prevention"])
#                 st.markdown(
#                     f'<div class="tc-info-box"><h4>🛡️ Prevention Methods</h4><ul>{items_prev}</ul></div>',
#                     unsafe_allow_html=True,
#                 )
#             with c2:
#                 items_cause = "".join(f"<li>{c}</li>" for c in details["causes"])
#                 st.markdown(
#                     f'<div class="tc-info-box"><h4>🌱 Causes</h4><ul>{items_cause}</ul></div>',
#                     unsafe_allow_html=True,
#                 )
#                 items_care = "".join(f"<li>{r}</li>" for r in details["care_recommendations"])
#                 st.markdown(
#                     f'<div class="tc-info-box"><h4>💚 General Care Recommendations</h4><ul>{items_care}</ul></div>',
#                     unsafe_allow_html=True,
#                 )


# # ---------------------------------------------------------------------------
# # Page 3: Disease Information
# # ---------------------------------------------------------------------------
# def page_disease_info(status: Dict) -> None:
#     st.markdown('<div class="tc-section-title">📚 Supported Disease Encyclopedia</div>', unsafe_allow_html=True)
#     st.markdown(
#         '<div class="tc-section-sub">'
#         f"Reliable guidance for all {len(status['class_names'])} classes supported by the model "
#         f"(source: <em>{status['class_source']}</em>)."
#         "</div>",
#         unsafe_allow_html=True,
#     )

#     f1, f2 = st.columns([1.8, 1.0])
#     with f1:
#         search_query = st.text_input(
#             "Search diseases",
#             placeholder="e.g., blight, curl, mite, mold, healthy...",
#         ).strip().lower()
#     with f2:
#         categories = ["All", "Bacterial", "Fungal", "Viral", "Pest", "Healthy"]
#         selected_cat = st.selectbox("Filter by category", categories)

#     shown_count = 0
#     for idx, raw_name in enumerate(status["class_names"]):
#         info = get_disease_details(raw_name)
#         if selected_cat != "All" and info["category"] != selected_cat:
#             continue
#         if search_query:
#             haystack = " ".join(
#                 [
#                     info["display_name"],
#                     info["scientific_name"],
#                     info["category"],
#                     info["summary"],
#                     raw_name,
#                 ]
#             ).lower()
#             if search_query not in haystack:
#                 continue

#         shown_count += 1
#         cat_cls = category_badge_class(info["category"])
#         sev_cls = severity_badge_class(info["severity"])

#         with st.expander(f"[{idx}] {info['display_name']}  ·  {info['category']}  ·  Severity: {info['severity']}", expanded=(shown_count == 1 and bool(search_query))):
#             render_html(
#                 f"""
#                 <div style="margin-bottom:0.6rem;">
#                     <span class="tc-badge {cat_cls}">{info['category']}</span>
#                     <span class="tc-badge {sev_cls}">Severity: {info['severity']}</span>
#                     <span style="font-size:0.82rem; color:#4b6352;">Class label: <code>{raw_name}</code></span>
#                 </div>
#                 <p style="margin:0.2rem 0 0.5rem 0;"><strong>Scientific Name:</strong> <em>{info['scientific_name']}</em></p>
#                 <p style="color:#4b6352; margin-bottom:0.9rem;">{info['summary']}</p>
#                 """
#             )

#             col_a, col_b = st.columns(2)
#             with col_a:
#                 sym_html = "".join(f"<li>{x}</li>" for x in info["symptoms"])
#                 prev_html = "".join(f"<li>{x}</li>" for x in info["prevention"])
#                 st.markdown(f'<div class="tc-info-box"><h4>🔍 Symptoms</h4><ul>{sym_html}</ul></div>', unsafe_allow_html=True)
#                 st.markdown(f'<div class="tc-info-box"><h4>🛡️ Prevention Methods</h4><ul>{prev_html}</ul></div>', unsafe_allow_html=True)
#             with col_b:
#                 cause_html = "".join(f"<li>{x}</li>" for x in info["causes"])
#                 care_html = "".join(f"<li>{x}</li>" for x in info["care_recommendations"])
#                 st.markdown(f'<div class="tc-info-box"><h4>🌱 Causes</h4><ul>{cause_html}</ul></div>', unsafe_allow_html=True)
#                 st.markdown(f'<div class="tc-info-box"><h4>💚 General Care Recommendations</h4><ul>{care_html}</ul></div>', unsafe_allow_html=True)

#     if shown_count == 0:
#         st.info("No diseases match your current search or filter.")


# # ---------------------------------------------------------------------------
# # Page 4: Prediction History
# # ---------------------------------------------------------------------------
# def page_history() -> None:
#     st.markdown('<div class="tc-section-title">🕒 Prediction History</div>', unsafe_allow_html=True)
#     st.markdown(
#         '<div class="tc-section-sub">'
#         f"Real model predictions are stored locally in <code>history/{HISTORY_FILE.name}</code>."
#         "</div>",
#         unsafe_allow_html=True,
#     )

#     df = load_prediction_history()
#     summary = get_history_summary(df)

#     k1, k2, k3, k4 = st.columns(4)
#     kpis = [
#         (str(summary["total"]), "Total Scans"),
#         (str(summary["healthy_count"]), "Healthy Leaves"),
#         (str(summary["diseased_count"]), "Diseased Leaves"),
#         (f"{summary['avg_confidence']:.1f}%", "Avg Confidence"),
#     ]
#     for col, (val, label) in zip((k1, k2, k3, k4), kpis):
#         with col:
#             render_html(
#                 f"""
#                 <div class="tc-kpi">
#                     <div class="tc-kpi-val">{val}</div>
#                     <div class="tc-kpi-label">{label}</div>
#                 </div>
#                 """
#             )

#     if df.empty:
#         render_html(
#             """
#             <div class="tc-card" style="text-align:center; padding:2rem; margin-top:0.5rem;">
#                 <div style="font-size:2.3rem; margin-bottom:0.4rem;">📭</div>
#                 <h3>No Predictions Saved Yet</h3>
#                 <p>Once your trained model is loaded and you scan tomato leaves on the Disease Detection page, your records will appear here automatically.</p>
#             </div>
#             """
#         )
#         return

#     # Actions row: Search, Download CSV, Clear History
#     a1, a2, a3 = st.columns([2.2, 1.0, 1.0])
#     with a1:
#         filter_text = st.text_input(
#             "Filter history by image name or prediction",
#             placeholder="Type to filter records...",
#         ).strip().lower()
#     with a2:
#         st.write("")
#         csv_bytes = df.to_csv(index=False).encode("utf-8")
#         st.download_button(
#             "⬇️ Export CSV",
#             data=csv_bytes,
#             file_name="tomatocare_prediction_history.csv",
#             mime="text/csv",
#             use_container_width=True,
#         )
#     with a3:
#         st.write("")
#         if st.button("🗑️ Clear History", type="secondary", use_container_width=True):
#             st.session_state["confirm_clear_history"] = True

#     if st.session_state.get("confirm_clear_history", False):
#         st.warning("Are you sure you want to permanently delete all saved prediction records?")
#         yes_col, no_col, _ = st.columns([1, 1, 3])
#         with yes_col:
#             if st.button("Yes, Delete All", type="primary", use_container_width=True):
#                 clear_prediction_history()
#                 st.session_state["confirm_clear_history"] = False
#                 st.success("Prediction history cleared.")
#                 st.rerun()
#         with no_col:
#             if st.button("Cancel", type="secondary", use_container_width=True):
#                 st.session_state["confirm_clear_history"] = False
#                 st.rerun()

#     filtered_df = df.copy()
#     if filter_text:
#         mask = (
#             filtered_df["image_name"].astype(str).str.lower().str.contains(filter_text)
#             | filtered_df["prediction"].astype(str).str.lower().str.contains(filter_text)
#         )
#         filtered_df = filtered_df[mask]

#     display_df = filtered_df[["date_time", "image_name", "prediction", "confidence_pct", "model_file"]].copy()
#     display_df.columns = ["Date & Time", "Image Name", "Predicted Condition", "Confidence (%)", "Model File"]
#     st.dataframe(display_df, use_container_width=True, hide_index=True)

#     st.markdown("#### Prediction Distribution")
#     fig = plot_history_distribution(df)
#     st.pyplot(fig, use_container_width=True)
#     plt.close(fig)


# # ---------------------------------------------------------------------------
# # Page 5: About Page
# # ---------------------------------------------------------------------------
# def page_about(status: Dict) -> None:
#     st.markdown('<div class="tc-section-title">ℹ️ About TomatoCare AI</div>', unsafe_allow_html=True)
#     st.markdown(
#         '<div class="tc-section-sub">'
#         "Project overview, technology stack, deep learning model details, and important limitations."
#         "</div>",
#         unsafe_allow_html=True,
#     )

#     render_html(
#         """
#         <div class="tc-card">
#             <h3>Project Introduction</h3>
#             <p>
#                 <strong>TomatoCare AI</strong> is an educational college AI project designed to assist farmers,
#                 students, and home gardeners in recognizing common tomato leaf diseases early using computer vision
#                 and deep learning. Early detection helps reduce crop loss, improve plant management, and encourage
#                 timely consultation with agricultural specialists.
#             </p>
#         </div>
#         """
#     )

#     col1, col2 = st.columns(2)
#     with col1:
#         render_html(
#             f"""
#             <div class="tc-info-box">
#                 <h4>🧠 Deep Learning Model (Notebook Reference)</h4>
#                 <ul>
#                     <li><strong>Source Notebook:</strong> <code>{NOTEBOOK_REFERENCE['notebook_file']}</code></li>
#                     <li><strong>Architecture:</strong> DenseNet121 (frozen ImageNet base) + BatchNorm → Dense(256, ReLU) → Dropout(0.35) → BatchNorm → Dense(120, ReLU) → Dense(10, Softmax)</li>
#                     <li><strong>Input Shape:</strong> {NOTEBOOK_REFERENCE['input_size']}</li>
#                     <li><strong>Preprocessing:</strong> {NOTEBOOK_REFERENCE['preprocessing']}</li>
#                     <li><strong>Optimizer &amp; Loss:</strong> {NOTEBOOK_REFERENCE['optimizer']}, <code>{NOTEBOOK_REFERENCE['loss']}</code></li>
#                     <li><strong>Dataset Size (Notebook):</strong> {NOTEBOOK_REFERENCE['train_images']:,} train / {NOTEBOOK_REFERENCE['val_images']:,} val images ({NOTEBOOK_REFERENCE['num_classes']} classes)</li>
#                     <li><strong>Recorded Val Accuracy (Notebook):</strong> {NOTEBOOK_REFERENCE['best_val_accuracy_epoch4']*100:.2f}% at Epoch 4 · {NOTEBOOK_REFERENCE['final_eval_val_accuracy_epoch5']*100:.2f}% evaluated at Epoch 5 (val loss: {NOTEBOOK_REFERENCE['final_eval_val_loss_epoch5']:.4f})</li>
#                 </ul>
#             </div>
#             """
#         )

#     with col2:
#         live_metrics = status["training_metrics"]
#         if live_metrics:
#             live_html = (
#                 f"<li><strong>Trained On:</strong> {live_metrics.get('trained_at', 'N/A')}</li>"
#                 f"<li><strong>Local Val Accuracy:</strong> {live_metrics.get('val_accuracy', 0)*100:.2f}%</li>"
#                 f"<li><strong>Local Val Loss:</strong> {live_metrics.get('val_loss', 0):.4f}</li>"
#                 f"<li><strong>Epochs Completed:</strong> {live_metrics.get('epochs_completed', 'N/A')}</li>"
#             )
#         else:
#             live_html = "<li><strong>Local Training Metrics:</strong> Not yet generated (run <code>python train.py</code>).</li>"

#         render_html(
#             f"""
#             <div class="tc-info-box">
#                 <h4>⚡ Live System Diagnostics</h4>
#                 <ul>
#                     <li><strong>TensorFlow:</strong> {'Available (' + status['tf_info'] + ')' if status['tf_available'] else 'Not installed in this Python env'}</li>
#                     <li><strong>OpenCV:</strong> {'Available' if CV2_AVAILABLE else 'Not installed (Pillow fallback active)'}</li>
#                     <li><strong>Model File:</strong> <code>{status['model_filename'] or 'None found in model/'}</code></li>
#                     <li><strong>Model Size:</strong> {f"{status['model_size_mb']} MB" if status['model_size_mb'] else 'N/A'}</li>
#                     <li><strong>Class Order Source:</strong> {status['class_source']}</li>
#                     {live_html}
#                 </ul>
#             </div>
#             """
#         )

#     if CURVES_PATH.is_file():
#         st.markdown("#### Local Training Curves")
#         st.image(str(CURVES_PATH), caption="Accuracy and loss curves from your local training run (train.py).", use_container_width=True)

#     st.markdown("#### Technologies Used")
#     tech_df = pd.DataFrame(
#         [
#             ("Python", "Core programming language and backend logic"),
#             ("Streamlit", "Interactive, mobile-responsive web dashboard"),
#             ("TensorFlow / Keras", "DenseNet121 deep learning training and inference"),
#             ("OpenCV & Pillow", "Image validation, EXIF rotation, resizing & quality checks"),
#             ("NumPy & Pandas", "Numerical tensor operations and CSV history management"),
#             ("Matplotlib", "Confidence probability charts and history visualizations"),
#         ],
#         columns=["Technology", "Role in TomatoCare AI"],
#     )
#     st.dataframe(tech_df, use_container_width=True, hide_index=True)

#     st.markdown("#### Exact Class Index Order")
#     class_rows = [
#         {"Index": i, "Raw Folder / Model Label": raw, "Display Name": format_class_name(raw)}
#         for i, raw in enumerate(status["class_names"])
#     ]
#     st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)

#     render_html(
#         """
#         <div class="tc-callout tc-callout-warn">
#             <h4>⚠️ Project Limitations &amp; Disclaimer</h4>
#             <ul>
#                 <li><strong>Dataset Domain Gap:</strong> Models trained on lab-style leaf datasets (such as PlantVillage / Kaggle TomatoLeaf) may have lower accuracy on cluttered outdoor field photos with harsh shadows, overlapping leaves, or multiple diseases on one leaf.</li>
#                 <li><strong>Supported Classes Only:</strong> The classifier only recognizes the trained tomato leaf classes. Uploading non-tomato leaves or unrelated objects will still be forced into one of those classes by Softmax.</li>
#                 <li><strong>Single-Leaf Assumption:</strong> Works best with a sharp, well-lit close-up photo of one tomato leaf.</li>
#                 <li><strong>Not a Replacement for Experts:</strong> Always confirm high-severity diagnoses (such as Late Blight or TYLCV) with a qualified agricultural extension officer before applying chemical treatments.</li>
#             </ul>
#         </div>
#         """
#     )


# # ---------------------------------------------------------------------------
# # Main App Router
# # ---------------------------------------------------------------------------
# def main() -> None:
#     load_css()
#     status = get_model_status()

#     render_topbar(status)

#     if "pending_nav" in st.session_state:
#         st.session_state["nav_choice"] = st.session_state.pop("pending_nav")
#     elif "nav_choice" not in st.session_state:
#         st.session_state["nav_choice"] = NAV_PAGES[0]

#     selected_page = st.radio(
#         "Navigation",
#         NAV_PAGES,
#         horizontal=True,
#         label_visibility="collapsed",
#         key="nav_choice",
#     )

#     if selected_page == "🏠 Home":
#         page_home(status)
#     elif selected_page == "🔬 Disease Detection":
#         page_detection(status)
#     elif selected_page == "📚 Disease Info":
#         page_disease_info(status)
#     elif selected_page == "🕒 History":
#         page_history()
#     elif selected_page == "ℹ️ About":
#         page_about(status)

#     render_footer()


# if __name__ == "__main__":
#     main()


"""
TomatoCare AI — Tomato Leaf Disease Detection Web Application
=============================================================
A modern, responsive agricultural AI dashboard built with Streamlit,
TensorFlow/Keras, OpenCV, Pillow, NumPy, Pandas, and Matplotlib.

Run locally on Windows:
    streamlit run app.py

Access from Android mobile on the same Wi-Fi:
    streamlit run app.py --server.address 0.0.0.0 --server.port 8501
"""

import hashlib
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from disease_info import DISEASE_INFO, format_class_name, get_disease_details
from utils.history_utils import (
    HISTORY_FILE,
    clear_prediction_history,
    get_history_summary,
    load_prediction_history,
    save_prediction_record,
)
from utils.image_utils import (
    CV2_AVAILABLE,
    TARGET_IMAGE_SIZE,
    analyze_image_quality,
    create_preprocessed_preview,
    validate_and_load_image,
)
from utils.model_utils import (
    MODEL_DIR,
    NOTEBOOK_REFERENCE,
    get_model_status,
    load_keras_model,
    predict_disease,
)

# ---------------------------------------------------------------------------
# Page Configuration (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TomatoCare AI — Leaf Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"
STYLE_PATH = ASSETS_DIR / "style.css"
CURVES_PATH = MODEL_DIR / "training_curves.png"

NAV_PAGES = [
    "🏠 Home",
    "🔬 Disease Detection",
    "📚 Disease Info",
    "🕒 History",
    "ℹ️ About",
]


# ---------------------------------------------------------------------------
# Styling & Cached Model Loading
# ---------------------------------------------------------------------------
def load_css() -> None:
    """Inject custom green-and-white responsive stylesheet."""
    if STYLE_PATH.is_file():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained TomatoCare AI model (one-time)...")
def get_cached_model(model_path: str):
    """
    Cache the loaded Keras model across all reruns and predictions.
    The model is loaded ONCE instead of on every prediction.
    """
    return load_keras_model(model_path)


def navigate_to(page_name: str) -> None:
    """Switch the active navigation tab safely (applied before widget creation)."""
    st.session_state["pending_nav"] = page_name
    st.rerun()


def category_badge_class(category: str) -> str:
    """Map disease category to CSS badge class."""
    mapping = {
        "Healthy": "tc-badge-healthy",
        "Bacterial": "tc-badge-bacterial",
        "Fungal": "tc-badge-fungal",
        "Viral": "tc-badge-viral",
        "Pest": "tc-badge-pest",
    }
    return mapping.get(category, "tc-badge-fungal")


def severity_badge_class(severity: str) -> str:
    """Map severity level to CSS badge class."""
    mapping = {
        "Low": "tc-badge-low",
        "Medium": "tc-badge-medium",
        "High": "tc-badge-high",
    }
    return mapping.get(severity, "tc-badge-medium")


def render_html(html: str) -> None:
    """Render HTML cleanly without CommonMark treating indented lines as code blocks."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def render_topbar(status: Dict) -> None:
    """Render the branded TomatoCare AI header bar with live model status."""
    if status["ready_for_prediction"]:
        pill_html = (
            f'<span class="tc-status-pill tc-status-ready">'
            f'● Model Ready · {status["model_filename"]}</span>'
        )
    elif status["model_found"] and not status["tf_available"]:
        pill_html = (
            '<span class="tc-status-pill tc-status-pending">'
            '▲ Model Found · TensorFlow Needed</span>'
        )
    else:
        pill_html = (
            '<span class="tc-status-pill tc-status-pending">'
            '○ Training Model Not Found</span>'
        )

    render_html(
        f"""
        <div class="tc-topbar">
            <div class="tc-brand">
                <div class="tc-brand-icon">🌿</div>
                <div>
                    <div class="tc-brand-title">TomatoCare <span class="tc-brand-ai">AI</span></div>
                    <div class="tc-brand-sub">Deep Learning Tomato Leaf Disease Detection</div>
                </div>
            </div>
            <div>{pill_html}</div>
        </div>
        """
    )


def render_footer() -> None:
    """Render clean footer with educational disclaimer."""
    render_html(
        """
        <div class="tc-footer">
            <strong>TomatoCare AI</strong> · Built with Python, Streamlit, TensorFlow/Keras, OpenCV &amp; Pillow.<br>
            <span>College AI Project · Predictions are advisory and should be verified by an agricultural expert for critical crop decisions.</span>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Visualization Helpers (Matplotlib)
# ---------------------------------------------------------------------------
def plot_prediction_probabilities(all_predictions: List[Dict]) -> plt.Figure:
    """Create a clean horizontal probability bar chart for all model classes."""
    sorted_preds = list(reversed(all_predictions))
    labels = [p["display_name"] for p in sorted_preds]
    values = [p["confidence_pct"] for p in sorted_preds]

    colors = ["#bbf7d0"] * len(values)
    if colors:
        colors[-1] = "#16a34a"  # Highlight top predicted class

    fig, ax = plt.subplots(figsize=(7.5, max(3.6, len(labels) * 0.42)))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    bars = ax.barh(labels, values, color=colors, edgecolor="#86efac", height=0.66)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Model Confidence (%)", fontsize=10, fontweight="bold", color="#14532d")
    ax.set_title("Confidence Across All Supported Classes", fontsize=12, fontweight="bold", color="#14532d", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#86efac")
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#d8eadc")
    ax.spines["bottom"].set_color("#d8eadc")

    for bar, val in zip(bars, values):
        ax.text(
            val + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=8.5,
            fontweight="bold" if val == max(values) else "normal",
            color="#14532d",
        )

    ax.tick_params(axis="y", labelsize=9, colors="#16281c")
    ax.tick_params(axis="x", labelsize=8.5, colors="#4b6352")
    plt.tight_layout()
    return fig


def plot_history_distribution(df: pd.DataFrame) -> plt.Figure:
    """Create a horizontal bar chart showing prediction counts by class."""
    counts = df["prediction"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, max(2.8, len(counts) * 0.5)))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    bars = ax.barh(counts.index, counts.values, color="#16a34a", height=0.6)
    ax.set_xlabel("Number of Scans", fontsize=10, fontweight="bold", color="#14532d")
    ax.set_title("Scans by Predicted Condition", fontsize=12, fontweight="bold", color="#14532d", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#86efac")
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#d8eadc")
    ax.spines["bottom"].set_color("#d8eadc")

    max_val = int(counts.max()) if not counts.empty else 1
    ax.set_xlim(0, max_val + max(1, max_val * 0.18))
    for bar, val in zip(bars, counts.values):
        ax.text(
            val + 0.08,
            bar.get_y() + bar.get_height() / 2,
            str(int(val)),
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#14532d",
        )

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Page 1: Home Page
# ---------------------------------------------------------------------------
def page_home(status: Dict) -> None:
    num_classes = len(status["class_names"])
    ref_acc = f'{NOTEBOOK_REFERENCE["final_eval_val_accuracy_epoch5"] * 100:.1f}%*'
    live_status_label = "Active" if status["ready_for_prediction"] else "Setup Needed"

    render_html(
        f"""
        <div class="tc-hero">
            <div class="tc-hero-badge">🌱 Smart Agriculture · Deep Learning Powered</div>
            <h1>Protect Your Tomato Crop<br>with Early Leaf Disease Detection</h1>
            <p>
                TomatoCare AI analyzes tomato leaf photographs using a DenseNet121
                deep learning pipeline to identify common bacterial, fungal, viral,
                and pest-related diseases — delivering instant confidence scores and
                actionable care guidance right from your laptop or Android phone.
            </p>
            <div class="tc-hero-stats">
                <div class="tc-hero-stat">
                    <div class="tc-hero-stat-value">{num_classes} Classes</div>
                    <div class="tc-hero-stat-label">9 diseases + healthy leaf</div>
                </div>
                <div class="tc-hero-stat">
                    <div class="tc-hero-stat-value">DenseNet121</div>
                    <div class="tc-hero-stat-label">Transfer learning CNN</div>
                </div>
                <div class="tc-hero-stat">
                    <div class="tc-hero-stat-value">{ref_acc}</div>
                    <div class="tc-hero-stat-label">Ref. notebook val accuracy</div>
                </div>
                <div class="tc-hero-stat">
                    <div class="tc-hero-stat-value">{live_status_label}</div>
                    <div class="tc-hero-stat-label">Local trained model status</div>
                </div>
            </div>
        </div>
        """
    )

    cta1, cta2, cta3 = st.columns([1.4, 1.2, 2.4])
    with cta1:
        if st.button("🔬 Start Disease Detection", type="primary", use_container_width=True):
            navigate_to("🔬 Disease Detection")
    with cta2:
        if st.button("📚 Explore Disease Guide", type="secondary", use_container_width=True):
            navigate_to("📚 Disease Info")

    st.caption(
        "*Reference notebook metric recorded inside `tomato-leaf-disease-94-accuracy.ipynb` "
        "(94.00% evaluated val accuracy at Epoch 5 on 1,000 validation images). "
        "It is NOT a live measurement until your own trained model is placed in `model/`."
    )

    if not status["ready_for_prediction"]:
        render_html(
            """
            <div class="tc-callout tc-callout-warn">
                <h4>⚠️ Trained Model Not Loaded Yet</h4>
                <p>
                    Your project folder includes the training notebook (<code>tomato-leaf-disease-94-accuracy.ipynb</code>),
                    but no saved model file (<code>.keras</code> or <code>.h5</code>) exists in <code>model/</code> yet.
                    To enable real AI predictions, train the model with <code>python train.py</code> (or export it from Kaggle)
                    and place it inside <code>model/</code>. TomatoCare AI will <strong>never</strong> show fake or random predictions.
                </p>
            </div>
            """
        )

    st.markdown('<div class="tc-section-title">How TomatoCare AI Works</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="tc-section-sub">Four simple steps from a leaf photo to clear crop care guidance.</div>',
        unsafe_allow_html=True,
    )

    steps = st.columns(4)
    step_data = [
        ("1", "📸", "Upload Leaf Photo", "Take or upload a clear JPG, JPEG, or PNG image of a single tomato leaf in natural light."),
        ("2", "⚙️", "Image Preprocessing", "The app validates the photo, converts to RGB, resizes to 256×256 px, and scales pixels to [0, 1]."),
        ("3", "🧠", "Deep Learning Inference", "The trained DenseNet121 neural network evaluates visual leaf patterns across all 10 classes."),
        ("4", "📋", "Results & Care Plan", "View the predicted disease, exact confidence percentages, symptoms, causes, and prevention tips."),
    ]
    for col, (num, icon, title, desc) in zip(steps, step_data):
        with col:
            render_html(
                f"""
                <div class="tc-card">
                    <div class="tc-step-num">{num}</div>
                    <div class="tc-card-icon">{icon}</div>
                    <h3>{title}</h3>
                    <p>{desc}</p>
                </div>
                """
            )

    st.markdown('<div class="tc-section-title">Key Features</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="tc-section-sub">Built for accuracy, clarity, and mobile usability in college demos and field use.</div>',
        unsafe_allow_html=True,
    )

    feat_cols = st.columns(3)
    features = [
        ("🎯", "Honest Real Inference", "Runs your actual TensorFlow/Keras model with cached single-load execution. Zero fabricated predictions."),
        ("📱", "Mobile-Responsive UI", "Clean green-and-white cards designed to adapt smoothly across Windows laptops, tablets, and Android phones."),
        ("🕒", "Local History Tracking", "Automatically logs real predictions with filename, class, confidence, and timestamp to local CSV storage."),
    ]
    for col, (icon, title, desc) in zip(feat_cols, features):
        with col:
            render_html(
                f"""
                <div class="tc-card">
                    <div class="tc-card-icon">{icon}</div>
                    <h3>{title}</h3>
                    <p>{desc}</p>
                </div>
                """
            )


# ---------------------------------------------------------------------------
# Page 2: AI Disease Detection
# ---------------------------------------------------------------------------
def page_detection(status: Dict) -> None:
    st.markdown('<div class="tc-section-title">🔬 AI Disease Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="tc-section-sub">'
        "Upload a clear photo of a tomato leaf (JPG, JPEG, or PNG). "
        "For best results, place one leaf on a plain background in good daylight."
        "</div>",
        unsafe_allow_html=True,
    )

    # Clear notice if real model is not ready
    if not status["ready_for_prediction"]:
        if not status["model_found"]:
            render_html(
                """
                <div class="tc-callout tc-callout-warn">
                    <h4>⚠️ Real Model Not Available Yet — Prediction Disabled</h4>
                    <p>
                        No trained model file (<code>.keras</code> / <code>.h5</code>) was found in the <code>model/</code> folder.
                        You can still upload an image below to test <strong>file validation, EXIF auto-rotation, 256×256 preprocessing preview,
                        and OpenCV photo quality checks</strong>, but disease classification will remain disabled until you add a trained model.
                    </p>
                    <ul>
                        <li><strong>Train locally:</strong> Place the dataset in <code>data/train/</code> &amp; <code>data/val/</code> and run <code>python train.py</code>.</li>
                        <li><strong>Or export from Kaggle:</strong> Add <code>model.save("tomato_model.keras")</code> to your notebook and copy it into <code>model/</code>.</li>
                    </ul>
                </div>
                """
            )
        elif not status["tf_available"]:
            render_html(
                f"""
                <div class="tc-callout tc-callout-warn">
                    <h4>⚠️ TensorFlow Is Not Available in This Python Environment</h4>
                    <p>
                        A model file (<code>{status['model_filename']}</code>) was detected, but TensorFlow could not be imported:
                        <code>{status['tf_info']}</code>
                    </p>
                    <p>Install TensorFlow in a supported Python environment (Python 3.10–3.12 recommended) and restart the app.</p>
                </div>
                """
            )

    uploaded_file = st.file_uploader(
        "Upload a tomato leaf image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        help="Maximum file size: 15 MB. Clear close-up photos of a single leaf work best.",
    )

    if uploaded_file is None:
        render_html(
            """
            <div class="tc-card" style="text-align:center; padding: 2rem;">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🍃</div>
                <h3>Ready to Scan a Tomato Leaf</h3>
                <p>Click <strong>Browse files</strong> above or drag &amp; drop a tomato leaf photo from your computer or phone camera.</p>
            </div>
            """
        )
        return

    # Validate & safely load the uploaded image
    try:
        pil_image, meta = validate_and_load_image(uploaded_file)
    except ValueError as err:
        st.error(f"❌ Invalid Image: {err}")
        return
    except Exception as exc:
        st.error(f"❌ Unexpected error while reading the image: {exc}")
        return

    # Compute unique image hash so reruns don't duplicate history records
    img_bytes = uploaded_file.getvalue()
    image_hash = hashlib.sha256(img_bytes).hexdigest()[:16]

    quality = analyze_image_quality(pil_image)
    preview_256 = create_preprocessed_preview(pil_image)

    left_col, right_col = st.columns([1.0, 1.15], gap="large")

    with left_col:
        st.markdown("#### Uploaded Image")
        st.image(pil_image, caption=f"{meta['filename']} ({meta['width']}×{meta['height']} px · {meta['size_kb']} KB)", use_container_width=True)

        with st.expander("🔍 View Preprocessed Model Input (256×256 RGB) & Quality Check"):
            q1, q2 = st.columns([1, 1.3])
            with q1:
                st.image(preview_256, caption="Resized 256×256 RGB", use_container_width=True)
            with q2:
                st.markdown(f"**Format:** {meta['format']} (original mode: `{meta['original_mode']}`)")
                st.markdown(f"**Brightness:** `{quality['brightness']}` / 255")
                if CV2_AVAILABLE:
                    st.markdown(f"**Sharpness (Laplacian):** `{quality['sharpness']}`")
                st.markdown(f"**Green Foliage Area:** `{quality['green_ratio_pct']}%`")
                st.markdown(f"**Normalization:** `pixel / 255.0` → `[0.0, 1.0]`")

            for warning_msg in quality["warnings"]:
                st.warning(f"📷 Photo Tip: {warning_msg}")

    with right_col:
        st.markdown("#### Analysis Result")

        if not status["ready_for_prediction"]:
            st.info(
                "✅ Image uploaded and validated successfully! Preprocessing and quality checks are complete.\n\n"
                "🔒 **AI Disease Prediction is paused** because no trained model is currently loaded in `model/`. "
                "Once you place your trained `.keras` or `.h5` file in `model/` and refresh, clicking **Analyze Leaf** "
                "will run the real DenseNet121 model on this image."
            )
            return

        # Button to trigger real inference (or auto-run after upload? Button gives crisp control)
        analyze_clicked = st.button("🧠 Analyze Leaf with AI", type="primary", use_container_width=True)

        # Keep last prediction for the same image in session_state
        cache_key = f"pred_{image_hash}"
        if analyze_clicked:
            try:
                model = get_cached_model(status["model_path"])
                with st.spinner("Running Deep Learning inference..."):
                    result = predict_disease(model, pil_image, status["class_names"])
                st.session_state[cache_key] = result

                # Save real prediction once per analysis click
                save_prediction_record(
                    image_name=meta["filename"],
                    prediction=result["display_name"],
                    raw_class=result["raw_class"],
                    confidence_pct=result["confidence_pct"],
                    model_file=status["model_filename"],
                )
                st.toast("Prediction saved to local history!", icon="✅")
            except ValueError as err:
                st.error(f"❌ Prediction Error: {err}")
                return
            except Exception as exc:
                st.error(f"❌ Failed to run model prediction: {exc}")
                return

        if cache_key not in st.session_state:
            render_html(
                """
                <div class="tc-card">
                    <h3>Ready to Analyze</h3>
                    <p>Click <strong>Analyze Leaf with AI</strong> above to run the loaded model on this tomato leaf image.</p>
                </div>
                """
            )
            return

        result = st.session_state[cache_key]
        details = get_disease_details(result["raw_class"])
        is_healthy = "healthy" in result["raw_class"].lower()
        is_high = details.get("severity") == "High" and not is_healthy

        card_class = "tc-result-healthy" if is_healthy else ("tc-result-severe" if is_high else "tc-result-disease")
        cat_cls = category_badge_class(details["category"])
        sev_cls = severity_badge_class(details["severity"])

        render_html(
            f"""
            <div class="tc-result-card {card_class}">
                <div class="tc-result-label">Predicted Condition</div>
                <div class="tc-result-title">{result['display_name']}</div>
                <div style="margin: 0.45rem 0 0.65rem 0;">
                    <span class="tc-badge {cat_cls}">{details['category']}</span>
                    <span class="tc-badge {sev_cls}">Severity: {details['severity']}</span>
                </div>
                <div class="tc-result-conf">Confidence: {result['confidence_pct']:.2f}%</div>
                <div style="font-size:0.82rem; color:#4b6352; margin-top:0.35rem;">
                    Model: <code>{status['model_filename']}</code> · Input: {result['input_size'][0]}×{result['input_size'][1]} RGB
                </div>
            </div>
            """
        )

        # Progress bar for visual confidence indicator
        st.progress(min(max(result["confidence_pct"] / 100.0, 0.0), 1.0))

        if result["confidence_pct"] < 60.0:
            st.warning(
                "⚠️ Low confidence prediction. Try uploading a sharper, closer photo of a single leaf "
                "in natural daylight, or verify the plant visually with an agricultural expert."
            )

        st.markdown("##### Top 3 Predictions")
        top_cols = st.columns(3)
        for col, item in zip(top_cols, result["top_3"]):
            with col:
                render_html(
                    f"""
                    <div class="tc-kpi" style="padding:0.75rem 0.6rem;">
                        <div class="tc-kpi-val" style="font-size:1.15rem;">{item['confidence_pct']:.1f}%</div>
                        <div class="tc-kpi-label" style="font-size:0.74rem;">{item['display_name']}</div>
                    </div>
                    """
                )

    # Full probability chart & disease care guidance below the fold
    cache_key = f"pred_{image_hash}"
    if status["ready_for_prediction"] and cache_key in st.session_state:
        result = st.session_state[cache_key]
        details = get_disease_details(result["raw_class"])

        st.markdown("---")
        tab_chart, tab_care = st.tabs(["📊 Class Probabilities", "🩺 Symptoms, Causes & Care"])

        with tab_chart:
            fig = plot_prediction_probabilities(result["all_predictions"])
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            with st.expander("View Raw Prediction Table"):
                df_probs = pd.DataFrame(result["all_predictions"])[
                    ["display_name", "raw_class", "confidence_pct"]
                ]
                df_probs.columns = ["Disease Name", "Model Label", "Confidence (%)"]
                st.dataframe(df_probs, use_container_width=True, hide_index=True)

        with tab_care:
            st.markdown(f"**Pathogen / Scientific Name:** *{details['scientific_name']}*")
            st.write(details["summary"])

            c1, c2 = st.columns(2)
            with c1:
                items_sym = "".join(f"<li>{s}</li>" for s in details["symptoms"])
                st.markdown(
                    f'<div class="tc-info-box"><h4>🔍 Symptoms</h4><ul>{items_sym}</ul></div>',
                    unsafe_allow_html=True,
                )
                items_prev = "".join(f"<li>{p}</li>" for p in details["prevention"])
                st.markdown(
                    f'<div class="tc-info-box"><h4>🛡️ Prevention Methods</h4><ul>{items_prev}</ul></div>',
                    unsafe_allow_html=True,
                )
            with c2:
                items_cause = "".join(f"<li>{c}</li>" for c in details["causes"])
                st.markdown(
                    f'<div class="tc-info-box"><h4>🌱 Causes</h4><ul>{items_cause}</ul></div>',
                    unsafe_allow_html=True,
                )
                items_care = "".join(f"<li>{r}</li>" for r in details["care_recommendations"])
                st.markdown(
                    f'<div class="tc-info-box"><h4>💚 General Care Recommendations</h4><ul>{items_care}</ul></div>',
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# Page 3: Disease Information
# ---------------------------------------------------------------------------
def page_disease_info(status: Dict) -> None:
    st.markdown('<div class="tc-section-title">📚 Supported Disease Encyclopedia</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="tc-section-sub">'
        f"Reliable guidance for all {len(status['class_names'])} classes supported by the model "
        f"(source: <em>{status['class_source']}</em>)."
        "</div>",
        unsafe_allow_html=True,
    )

    f1, f2 = st.columns([1.8, 1.0])
    with f1:
        search_query = st.text_input(
            "Search diseases",
            placeholder="e.g., blight, curl, mite, mold, healthy...",
        ).strip().lower()
    with f2:
        categories = ["All", "Bacterial", "Fungal", "Viral", "Pest", "Healthy"]
        selected_cat = st.selectbox("Filter by category", categories)

    shown_count = 0
    for idx, raw_name in enumerate(status["class_names"]):
        info = get_disease_details(raw_name)
        if selected_cat != "All" and info["category"] != selected_cat:
            continue
        if search_query:
            haystack = " ".join(
                [
                    info["display_name"],
                    info["scientific_name"],
                    info["category"],
                    info["summary"],
                    raw_name,
                ]
            ).lower()
            if search_query not in haystack:
                continue

        shown_count += 1
        cat_cls = category_badge_class(info["category"])
        sev_cls = severity_badge_class(info["severity"])

        with st.expander(f"[{idx}] {info['display_name']}  ·  {info['category']}  ·  Severity: {info['severity']}", expanded=(shown_count == 1 and bool(search_query))):
            render_html(
                f"""
                <div style="margin-bottom:0.6rem;">
                    <span class="tc-badge {cat_cls}">{info['category']}</span>
                    <span class="tc-badge {sev_cls}">Severity: {info['severity']}</span>
                    <span style="font-size:0.82rem; color:#4b6352;">Class label: <code>{raw_name}</code></span>
                </div>
                <p style="margin:0.2rem 0 0.5rem 0;"><strong>Scientific Name:</strong> <em>{info['scientific_name']}</em></p>
                <p style="color:#4b6352; margin-bottom:0.9rem;">{info['summary']}</p>
                """
            )

            col_a, col_b = st.columns(2)
            with col_a:
                sym_html = "".join(f"<li>{x}</li>" for x in info["symptoms"])
                prev_html = "".join(f"<li>{x}</li>" for x in info["prevention"])
                st.markdown(f'<div class="tc-info-box"><h4>🔍 Symptoms</h4><ul>{sym_html}</ul></div>', unsafe_allow_html=True)
                st.markdown(f'<div class="tc-info-box"><h4>🛡️ Prevention Methods</h4><ul>{prev_html}</ul></div>', unsafe_allow_html=True)
            with col_b:
                cause_html = "".join(f"<li>{x}</li>" for x in info["causes"])
                care_html = "".join(f"<li>{x}</li>" for x in info["care_recommendations"])
                st.markdown(f'<div class="tc-info-box"><h4>🌱 Causes</h4><ul>{cause_html}</ul></div>', unsafe_allow_html=True)
                st.markdown(f'<div class="tc-info-box"><h4>💚 General Care Recommendations</h4><ul>{care_html}</ul></div>', unsafe_allow_html=True)

    if shown_count == 0:
        st.info("No diseases match your current search or filter.")


# ---------------------------------------------------------------------------
# Page 4: Prediction History
# ---------------------------------------------------------------------------
def page_history() -> None:
    st.markdown('<div class="tc-section-title">🕒 Prediction History</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="tc-section-sub">'
        f"Real model predictions are stored locally in <code>history/{HISTORY_FILE.name}</code>."
        "</div>",
        unsafe_allow_html=True,
    )

    df = load_prediction_history()
    summary = get_history_summary(df)

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        (str(summary["total"]), "Total Scans"),
        (str(summary["healthy_count"]), "Healthy Leaves"),
        (str(summary["diseased_count"]), "Diseased Leaves"),
        (f"{summary['avg_confidence']:.1f}%", "Avg Confidence"),
    ]
    for col, (val, label) in zip((k1, k2, k3, k4), kpis):
        with col:
            render_html(
                f"""
                <div class="tc-kpi">
                    <div class="tc-kpi-val">{val}</div>
                    <div class="tc-kpi-label">{label}</div>
                </div>
                """
            )

    if df.empty:
        render_html(
            """
            <div class="tc-card" style="text-align:center; padding:2rem; margin-top:0.5rem;">
                <div style="font-size:2.3rem; margin-bottom:0.4rem;">📭</div>
                <h3>No Predictions Saved Yet</h3>
                <p>Once your trained model is loaded and you scan tomato leaves on the Disease Detection page, your records will appear here automatically.</p>
            </div>
            """
        )
        return

    # Actions row: Search, Download CSV, Clear History
    a1, a2, a3 = st.columns([2.2, 1.0, 1.0])
    with a1:
        filter_text = st.text_input(
            "Filter history by image name or prediction",
            placeholder="Type to filter records...",
        ).strip().lower()
    with a2:
        st.write("")
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Export CSV",
            data=csv_bytes,
            file_name="tomatocare_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with a3:
        st.write("")
        if st.button("🗑️ Clear History", type="secondary", use_container_width=True):
            st.session_state["confirm_clear_history"] = True

    if st.session_state.get("confirm_clear_history", False):
        st.warning("Are you sure you want to permanently delete all saved prediction records?")
        yes_col, no_col, _ = st.columns([1, 1, 3])
        with yes_col:
            if st.button("Yes, Delete All", type="primary", use_container_width=True):
                clear_prediction_history()
                st.session_state["confirm_clear_history"] = False
                st.success("Prediction history cleared.")
                st.rerun()
        with no_col:
            if st.button("Cancel", type="secondary", use_container_width=True):
                st.session_state["confirm_clear_history"] = False
                st.rerun()

    filtered_df = df.copy()
    if filter_text:
        mask = (
            filtered_df["image_name"].astype(str).str.lower().str.contains(filter_text, regex=False)
            | filtered_df["prediction"].astype(str).str.lower().str.contains(filter_text, regex=False)
        )
        filtered_df = filtered_df[mask]

    display_df = filtered_df[["date_time", "image_name", "prediction", "confidence_pct", "model_file"]].copy()
    display_df.columns = ["Date & Time", "Image Name", "Predicted Condition", "Confidence (%)", "Model File"]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("#### Prediction Distribution")
    fig = plot_history_distribution(df)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 5: About Page
# ---------------------------------------------------------------------------
def page_about(status: Dict) -> None:
    st.markdown('<div class="tc-section-title">ℹ️ About TomatoCare AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="tc-section-sub">'
        "Project overview, technology stack, deep learning model details, and important limitations."
        "</div>",
        unsafe_allow_html=True,
    )

    render_html(
        """
        <div class="tc-card">
            <h3>Project Introduction</h3>
            <p>
                <strong>TomatoCare AI</strong> is an educational college AI project designed to assist farmers,
                students, and home gardeners in recognizing common tomato leaf diseases early using computer vision
                and deep learning. Early detection helps reduce crop loss, improve plant management, and encourage
                timely consultation with agricultural specialists.
            </p>
        </div>
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        render_html(
            f"""
            <div class="tc-info-box">
                <h4>🧠 Deep Learning Model (Notebook Reference)</h4>
                <ul>
                    <li><strong>Source Notebook:</strong> <code>{NOTEBOOK_REFERENCE['notebook_file']}</code></li>
                    <li><strong>Architecture:</strong> DenseNet121 (frozen ImageNet base) + BatchNorm → Dense(256, ReLU) → Dropout(0.35) → BatchNorm → Dense(120, ReLU) → Dense(10, Softmax)</li>
                    <li><strong>Input Shape:</strong> {NOTEBOOK_REFERENCE['input_size']}</li>
                    <li><strong>Preprocessing:</strong> {NOTEBOOK_REFERENCE['preprocessing']}</li>
                    <li><strong>Optimizer &amp; Loss:</strong> {NOTEBOOK_REFERENCE['optimizer']}, <code>{NOTEBOOK_REFERENCE['loss']}</code></li>
                    <li><strong>Dataset Size (Notebook):</strong> {NOTEBOOK_REFERENCE['train_images']:,} train / {NOTEBOOK_REFERENCE['val_images']:,} val images ({NOTEBOOK_REFERENCE['num_classes']} classes)</li>
                    <li><strong>Recorded Val Accuracy (Notebook):</strong> {NOTEBOOK_REFERENCE['best_val_accuracy_epoch4']*100:.2f}% at Epoch 4 · {NOTEBOOK_REFERENCE['final_eval_val_accuracy_epoch5']*100:.2f}% evaluated at Epoch 5 (val loss: {NOTEBOOK_REFERENCE['final_eval_val_loss_epoch5']:.4f})</li>
                </ul>
            </div>
            """
        )

    with col2:
        live_metrics = status["training_metrics"]
        if live_metrics:
            live_html = (
                f"<li><strong>Trained On:</strong> {live_metrics.get('trained_at', 'N/A')}</li>"
                f"<li><strong>Local Val Accuracy:</strong> {live_metrics.get('val_accuracy', 0)*100:.2f}%</li>"
                f"<li><strong>Local Val Loss:</strong> {live_metrics.get('val_loss', 0):.4f}</li>"
                f"<li><strong>Epochs Completed:</strong> {live_metrics.get('epochs_completed', 'N/A')}</li>"
            )
        else:
            live_html = "<li><strong>Local Training Metrics:</strong> Not yet generated (run <code>python train.py</code>).</li>"

        render_html(
            f"""
            <div class="tc-info-box">
                <h4>⚡ Live System Diagnostics</h4>
                <ul>
                    <li><strong>TensorFlow:</strong> {'Available (' + status['tf_info'] + ')' if status['tf_available'] else 'Not installed in this Python env'}</li>
                    <li><strong>OpenCV:</strong> {'Available' if CV2_AVAILABLE else 'Not installed (Pillow fallback active)'}</li>
                    <li><strong>Model File:</strong> <code>{status['model_filename'] or 'None found in model/'}</code></li>
                    <li><strong>Model Size:</strong> {f"{status['model_size_mb']} MB" if status['model_size_mb'] else 'N/A'}</li>
                    <li><strong>Class Order Source:</strong> {status['class_source']}</li>
                    {live_html}
                </ul>
            </div>
            """
        )

    if CURVES_PATH.is_file():
        st.markdown("#### Local Training Curves")
        st.image(str(CURVES_PATH), caption="Accuracy and loss curves from your local training run (train.py).", use_container_width=True)

    st.markdown("#### Technologies Used")
    tech_df = pd.DataFrame(
        [
            ("Python", "Core programming language and backend logic"),
            ("Streamlit", "Interactive, mobile-responsive web dashboard"),
            ("TensorFlow / Keras", "DenseNet121 deep learning training and inference"),
            ("OpenCV & Pillow", "Image validation, EXIF rotation, resizing & quality checks"),
            ("NumPy & Pandas", "Numerical tensor operations and CSV history management"),
            ("Matplotlib", "Confidence probability charts and history visualizations"),
        ],
        columns=["Technology", "Role in TomatoCare AI"],
    )
    st.dataframe(tech_df, use_container_width=True, hide_index=True)

    st.markdown("#### Exact Class Index Order")
    class_rows = [
        {"Index": i, "Raw Folder / Model Label": raw, "Display Name": format_class_name(raw)}
        for i, raw in enumerate(status["class_names"])
    ]
    st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)

    render_html(
        """
        <div class="tc-callout tc-callout-warn">
            <h4>⚠️ Project Limitations &amp; Disclaimer</h4>
            <ul>
                <li><strong>Dataset Domain Gap:</strong> Models trained on lab-style leaf datasets (such as PlantVillage / Kaggle TomatoLeaf) may have lower accuracy on cluttered outdoor field photos with harsh shadows, overlapping leaves, or multiple diseases on one leaf.</li>
                <li><strong>Supported Classes Only:</strong> The classifier only recognizes the trained tomato leaf classes. Uploading non-tomato leaves or unrelated objects will still be forced into one of those classes by Softmax.</li>
                <li><strong>Single-Leaf Assumption:</strong> Works best with a sharp, well-lit close-up photo of one tomato leaf.</li>
                <li><strong>Not a Replacement for Experts:</strong> Always confirm high-severity diagnoses (such as Late Blight or TYLCV) with a qualified agricultural extension officer before applying chemical treatments.</li>
            </ul>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Main App Router
# ---------------------------------------------------------------------------
def main() -> None:
    load_css()
    status = get_model_status()

    render_topbar(status)

    if "pending_nav" in st.session_state:
        st.session_state["nav_choice"] = st.session_state.pop("pending_nav")
    elif "nav_choice" not in st.session_state:
        st.session_state["nav_choice"] = NAV_PAGES[0]

    selected_page = st.radio(
        "Navigation",
        NAV_PAGES,
        horizontal=True,
        label_visibility="collapsed",
        key="nav_choice",
    )

    if selected_page == "🏠 Home":
        page_home(status)
    elif selected_page == "🔬 Disease Detection":
        page_detection(status)
    elif selected_page == "📚 Disease Info":
        page_disease_info(status)
    elif selected_page == "🕒 History":
        page_history()
    elif selected_page == "ℹ️ About":
        page_about(status)

    render_footer()


if __name__ == "__main__":
    main()