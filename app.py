"""Premium mobile-first Streamlit interface for AI Spam Detector."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.predict import (
    ModelNotFoundError,
    load_or_train_model,
    predict_message,
)


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "spam_classifier.joblib"
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "SMSSpamCollection"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
ASSET_PATH = PROJECT_ROOT / "assets" / "cyber_ai_visual.svg"
GITHUB_URL = "https://github.com/Saurav-S-Mehta-07/AI_Spam_Detector"
MAX_INPUT_LENGTH = 10_000

EXAMPLES = {
    "Bank KYC": "URGENT: Your bank KYC is incomplete. Verify your account now at http://bit.ly/verify-kyc and share your OTP.",
    "Fake prize": "CONGRATULATIONS! You won a £1000 cash prize. Call 09061701461 now to claim your reward.",
    "Delivery": "Your parcel is held at customs. Pay a small release fee immediately at www.delivery-fee.example to avoid return.",
    "Personal": "Hi, are we still meeting for lunch tomorrow? I can come after 2.",
    "Service": "Your monthly service statement is ready. Sign in through the official app to review it.",
}


@st.cache_resource(show_spinner=False)
def get_model() -> Any:
    """Load the saved model or train only when necessary."""
    return load_or_train_model(MODEL_PATH, DATASET_PATH)


def asset_data_uri() -> str:
    """Return the local SVG artwork as an embedded data URI."""
    svg = ASSET_PATH.read_text(encoding="utf-8")
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def read_metadata() -> dict[str, Any]:
    """Read model metadata when available."""
    if not METADATA_PATH.is_file():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def populate_example(example_text: str) -> None:
    """Populate the input without automatically predicting."""
    st.session_state.sms_input = example_text
    st.session_state.result = None


def clear_input() -> None:
    """Clear the input and result."""
    st.session_state.sms_input = ""
    st.session_state.result = None


def theme_css(dark: bool) -> str:
    """Return the complete theme-aware CSS."""
    variables = (
        """
        --bg:#070b14; --surface:rgba(16,23,38,.93); --surface-solid:#101726;
        --surface-2:#141d2d; --text:#f7f9fc; --muted:#9aa8bd;
        --border:rgba(148,163,184,.18); --primary:#7b88ff;
        --primary-2:#a678ff; --success:#59ddb0; --danger:#ff7184;
        --warning:#ffc26b; --shadow:rgba(0,0,0,.42);
        """
        if dark
        else """
        --bg:#f4f7fb; --surface:rgba(255,255,255,.94); --surface-solid:#ffffff;
        --surface-2:#f8faff; --text:#172033; --muted:#66758b;
        --border:#dde5ef; --primary:#4f67ea; --primary-2:#8658ea;
        --success:#13886d; --danger:#d92d4c; --warning:#ad6200;
        --shadow:rgba(30,41,59,.10);
        """
    )
    return f"""
    <style>
    :root {{{variables}}}
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
        background:var(--bg)!important; color:var(--text)!important;
    }}
    [data-testid="stAppViewContainer"] {{
        background:
          radial-gradient(circle at 85% 8%, color-mix(in srgb,var(--primary) 13%,transparent),transparent 25%),
          radial-gradient(circle at 10% 60%, color-mix(in srgb,var(--primary-2) 8%,transparent),transparent 22%),
          var(--bg)!important;
    }}
    [data-testid="stHeader"] {{
        background:transparent!important; height:0!important;
    }}
    [data-testid="stMainBlockContainer"] {{
        max-width:1120px!important; padding:1rem 1.25rem 3rem!important;
    }}
    [data-testid="stSidebar"] {{
        background:var(--surface-solid)!important;
        border-right:1px solid var(--border)!important;
    }}
    [data-testid="stSidebar"] > div:first-child {{
        padding-top:1.1rem!important;
    }}
    [data-testid="stSidebar"] * {{
        color:var(--text)!important;
    }}
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stCaption {{
        color:var(--muted)!important;
    }}
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarExpandButton"] {{
        color:var(--text)!important;
    }}
    [data-testid="stSidebar"] [data-testid="stToggle"] label {{
        color:var(--text)!important;
    }}
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background:var(--surface)!important;
        border:1px solid var(--border)!important;
        border-radius:22px!important;
        padding:1.35rem!important;
        box-shadow:0 22px 60px var(--shadow)!important;
    }}
    .topbar {{
        display:flex; align-items:center; justify-content:space-between;
        gap:.75rem; padding:.25rem 0 .85rem;
    }}
    .brand {{
        display:flex; align-items:center; gap:.65rem; min-width:0;
    }}
    .brand-icon {{
        width:38px; height:38px; flex:0 0 38px; border-radius:12px;
        display:grid; place-items:center; color:white;
        background:linear-gradient(135deg,var(--primary),var(--primary-2));
        box-shadow:0 8px 24px color-mix(in srgb,var(--primary) 26%,transparent);
        font-size:1.05rem;
    }}
    .brand-name {{
        color:var(--text); font-weight:850; font-size:.88rem;
        letter-spacing:.07em; line-height:1.15;
    }}
    .brand-tag {{
        color:var(--muted); font-size:.68rem; margin-top:.12rem;
        white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
    }}
    .status {{
        display:inline-flex; align-items:center; gap:.38rem;
        padding:.38rem .55rem; border:1px solid var(--border);
        border-radius:999px; background:var(--surface);
        color:var(--success); font-size:.61rem; font-weight:850;
        letter-spacing:.06em; white-space:nowrap;
    }}
    .status-dot {{
        width:.42rem; height:.42rem; border-radius:50%;
        background:var(--success);
        box-shadow:0 0 0 3px color-mix(in srgb,var(--success) 15%,transparent);
    }}
    .status.unavailable {{color:var(--danger);}}
    .status.unavailable .status-dot {{background:var(--danger);}}
    .hero {{
        display:grid; grid-template-columns:minmax(0,1.18fr) minmax(220px,.82fr);
        align-items:center; gap:1.25rem; padding:1.2rem 0 1.35rem;
    }}
    .eyebrow {{
        color:var(--primary); font-size:.68rem; font-weight:850;
        letter-spacing:.13em; text-transform:uppercase;
    }}
    .hero h1 {{
        color:var(--text)!important; font-size:clamp(2.25rem,5vw,4.25rem)!important;
        line-height:1.03!important; letter-spacing:-.05em!important;
        margin:.55rem 0 .8rem!important; font-weight:850!important;
    }}
    .hero p {{
        color:var(--muted)!important; font-size:clamp(.95rem,1.6vw,1.12rem)!important;
        line-height:1.55!important; max-width:620px; margin:0!important;
    }}
    .hero-visual {{
        width:100%; max-width:390px; justify-self:end;
        filter:drop-shadow(0 18px 34px color-mix(in srgb,var(--primary) 18%,transparent));
        animation:float 5s ease-in-out infinite;
    }}
    @keyframes float {{
        0%,100% {{transform:translateY(0);}}
        50% {{transform:translateY(-7px);}}
    }}
    .checker-head {{
        display:flex; align-items:flex-start; justify-content:space-between;
        gap:1rem; margin-bottom:.9rem;
    }}
    .checker h2 {{
        color:var(--text)!important; font-size:1.25rem!important;
        margin:0!important; font-weight:850!important;
    }}
    .checker-kicker {{
        color:var(--muted)!important; font-size:.82rem!important;
        margin:.28rem 0 0!important;
    }}
    .secure-chip {{
        display:inline-flex; align-items:center; gap:.35rem;
        color:var(--success); border:1px solid var(--border);
        background:var(--surface-2); border-radius:999px;
        padding:.35rem .55rem; font-size:.64rem; font-weight:800;
        white-space:nowrap;
    }}
    [data-testid="stTextArea"] textarea {{
        background:var(--surface-2)!important; color:var(--text)!important;
        border:1px solid var(--border)!important; border-radius:14px!important;
        min-height:145px!important; padding:.9rem!important;
        font-size:1rem!important; line-height:1.55!important;
        resize:vertical!important;
    }}
    [data-testid="stTextArea"] textarea::placeholder {{
        color:var(--muted)!important; opacity:.7;
    }}
    [data-testid="stTextArea"] textarea:focus {{
        border-color:var(--primary)!important;
        box-shadow:0 0 0 3px color-mix(in srgb,var(--primary) 15%,transparent)!important;
    }}
    .counter {{
        color:var(--muted); font-size:.72rem; text-align:right;
        margin:.2rem 0 .7rem;
    }}
    [data-testid="stButton"] button {{
        min-height:48px!important; border-radius:12px!important;
        border:1px solid var(--border)!important;
        background:var(--surface-solid)!important;
        color:var(--text)!important; font-weight:750!important;
    }}
    [data-testid="stButton"] button:hover {{
        border-color:var(--primary)!important;
        color:var(--primary)!important;
    }}
    [data-testid="stButton"] button[kind="primary"] {{
        background:linear-gradient(135deg,var(--primary),var(--primary-2))!important;
        border:none!important; color:white!important;
        box-shadow:0 10px 28px color-mix(in srgb,var(--primary) 27%,transparent)!important;
    }}
    [data-testid="stButton"] button[kind="primary"]:hover {{
        color:white!important; filter:brightness(1.06);
    }}
    [data-testid="stAlert"] {{border-radius:13px!important;}}
    .result {{
        border-radius:17px; padding:1.15rem; margin-top:1rem;
        border:1px solid var(--border); background:var(--surface-2);
        overflow-wrap:anywhere;
    }}
    .result.spam {{border-left:5px solid var(--danger);}}
    .result.genuine {{border-left:5px solid var(--success);}}
    .result-label {{
        color:var(--muted); font-size:.67rem; font-weight:850;
        letter-spacing:.1em;
    }}
    .result-title {{
        color:var(--text); font-size:1.32rem; font-weight:850;
        margin:.28rem 0 .42rem;
    }}
    .result.spam .result-title {{color:var(--danger);}}
    .result.genuine .result-title {{color:var(--success);}}
    .result-copy {{color:var(--muted); line-height:1.48; font-size:.88rem;}}
    .confidence {{color:var(--text); font-weight:850; margin-top:.65rem;}}
    .examples {{
        margin-top:1.35rem; padding-top:1.1rem;
        border-top:1px solid var(--border);
    }}
    .examples-title {{
        color:var(--text); font-size:.93rem; font-weight:850; margin-bottom:.25rem;
    }}
    .examples-copy {{
        color:var(--muted); font-size:.75rem; margin-bottom:.75rem;
    }}
    .safety {{
        display:flex; gap:.75rem; align-items:flex-start;
        background:color-mix(in srgb,var(--warning) 8%,var(--surface));
        border:1px solid color-mix(in srgb,var(--warning) 25%,var(--border));
        border-radius:16px; padding:.95rem 1rem; margin-top:1.15rem;
        color:var(--text);
    }}
    .safety strong {{display:block; font-size:.83rem; margin-bottom:.18rem;}}
    .safety span {{color:var(--muted); font-size:.76rem; line-height:1.45;}}
    .footer {{
        border-top:1px solid var(--border); margin-top:1.35rem;
        padding-top:.9rem; color:var(--muted);
        display:flex; justify-content:space-between; gap:.8rem;
        flex-wrap:wrap; font-size:.72rem;
    }}
    .footer a {{color:var(--primary)!important; text-decoration:none!important;}}
    .tech {{display:flex; gap:.35rem; flex-wrap:wrap;}}
    .tech span {{
        border:1px solid var(--border); border-radius:999px;
        padding:.25rem .45rem; background:var(--surface); color:var(--muted);
    }}
    .sidebar-title {{
        color:var(--text)!important; font-size:1.05rem!important;
        font-weight:850!important; margin:.2rem 0 .65rem!important;
    }}
    .sidebar-block {{
        border:1px solid var(--border); background:var(--surface-2);
        border-radius:14px; padding:.85rem; margin:.65rem 0;
    }}
    .sidebar-block strong {{color:var(--text);}}
    .sidebar-block p {{color:var(--muted)!important; font-size:.79rem!important; line-height:1.45!important;}}
    @media (max-width:640px) {{
        [data-testid="stMainBlockContainer"] {{
            padding:.7rem .8rem 2.2rem!important;
        }}
        .topbar {{padding-bottom:.55rem;}}
        .brand-icon {{width:34px;height:34px;flex-basis:34px;border-radius:10px;}}
        .brand-name {{font-size:.76rem;}}
        .brand-tag {{display:none;}}
        .status {{font-size:.54rem;padding:.31rem .43rem;}}
        .hero {{
            grid-template-columns:minmax(0,1fr) 92px;
            gap:.35rem; padding:.45rem 0 .55rem;
        }}
        .eyebrow {{font-size:.58rem;}}
        .hero h1 {{
            font-size:1.75rem!important; line-height:1.05!important;
            letter-spacing:-.045em!important; margin:.38rem 0 .45rem!important;
        }}
        .hero p {{font-size:.82rem!important; line-height:1.42!important;}}
        .hero-visual {{max-width:92px; align-self:end;}}
        .checker {{padding:.95rem;border-radius:17px;}}
        .checker-head {{margin-bottom:.65rem;}}
        .checker h2 {{font-size:1.05rem!important;}}
        .checker-kicker {{font-size:.72rem!important;}}
        .secure-chip {{display:none;}}
        [data-testid="stTextArea"] textarea {{
            min-height:90px!important; font-size:16px!important;
            padding:.78rem!important;
        }}
        .counter {{font-size:.66rem;margin:.15rem 0 .55rem;}}
        [data-testid="stHorizontalBlock"] {{
            flex-direction:row!important; gap:.55rem!important;
            flex-wrap:wrap!important;
        }}
        [data-testid="stHorizontalBlock"] > div {{
            width:calc(50% - .55rem)!important;
            flex:1 1 calc(50% - .55rem)!important;
        }}
        [data-testid="stButton"] button {{
            width:100%!important; min-height:48px!important;
            font-size:.84rem!important;
        }}
        .result {{padding:.95rem;border-radius:14px;}}
        .result-title {{font-size:1.12rem;}}
        .examples {{margin-top:1rem;padding-top:.85rem;}}
        .examples .stButton button {{
            min-height:43px!important; padding:.35rem!important;
            font-size:.72rem!important;
        }}
        .safety {{padding:.8rem .85rem;margin-top:.9rem;}}
        .footer {{margin-top:1rem;flex-direction:column;}}
    }}
    @media (max-width:380px) {{
        .hero {{grid-template-columns:minmax(0,1fr) 78px;}}
        .hero-visual {{max-width:78px;}}
        .hero h1 {{font-size:1.55rem!important;}}
        .status {{display:none;}}
    }}
    @media (prefers-reduced-motion:reduce) {{
        .hero-visual {{animation:none!important;}}
    }}
    </style>
    """


st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "sms_input" not in st.session_state:
    st.session_state.sms_input = ""
if "result" not in st.session_state:
    st.session_state.result = None

dark = bool(st.session_state.dark_mode)
st.markdown(theme_css(dark), unsafe_allow_html=True)

try:
    model = get_model()
    model_status = "ready"
except ModelNotFoundError as error:
    model_status = "missing"
    model_error = str(error)
except Exception as error:
    model_status = "error"
    model_error = f"Model startup failed: {error}"

metadata = read_metadata()
selected_algorithm = metadata.get("selected_algorithm", "Linear SVM")
selected_metrics = metadata.get("selected_metrics", {})

with st.sidebar:
    st.markdown('<div class="sidebar-title">Control centre</div>', unsafe_allow_html=True)
    st.toggle("Dark theme", key="dark_mode")
    st.caption("Theme preference is saved for this session.")
    st.markdown(
        """
        <div class="sidebar-block">
          <strong>About the project</strong>
          <p>AI Spam Detector checks SMS language patterns with a real TF-IDF and Machine Learning pipeline.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="sidebar-block">
          <strong>Technology stack</strong>
          <p>Python, NLTK, Pandas, Scikit-learn, TF-IDF, Joblib and Streamlit.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="sidebar-block">
          <strong>Model information</strong>
          <p>Selected algorithm: {selected_algorithm}<br>
          Spam recall: {selected_metrics.get("spam_recall", 0.898438):.4f}<br>
          Spam F1: {selected_metrics.get("spam_f1", 0.942623):.4f}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="sidebar-block">
          <strong>Safety information</strong>
          <p>Predictions are not a guarantee of safety. Never share OTPs, passwords or banking credentials through suspicious links.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

status_html = (
    '<div class="status"><span class="status-dot"></span>ML ENGINE ACTIVE</div>'
    if model_status == "ready"
    else '<div class="status unavailable"><span class="status-dot"></span>MODEL UNAVAILABLE</div>'
)

st.markdown(
    f"""
    <div class="topbar">
      <div class="brand">
        <div class="brand-icon">⌁</div>
        <div>
          <div class="brand-name">AI SPAM DETECTOR</div>
          <div class="brand-tag">Think before you click. Check before you trust.</div>
        </div>
      </div>
      {status_html}
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <section class="hero">
      <div>
        <div class="eyebrow">Intelligent SMS checker</div>
        <h1>Not every message deserves your trust.</h1>
        <p>Check suspicious SMS messages with the power of Machine Learning.</p>
      </div>
      <img class="hero-visual" src="{asset_data_uri()}">
    </section>
    """,
    unsafe_allow_html=True,
)

if model_status != "ready":
    st.error(model_error)
    st.info("Place the official dataset at data/raw/SMSSpamCollection or provide models/spam_classifier.joblib.")

with st.container(border=True):
    st.markdown(
        """
        <div class="checker-head">
          <div>
            <h2>Analyse your message</h2>
            <p class="checker-kicker">Paste an SMS. The classifier examines its language patterns.</p>
          </div>
          <div class="secure-chip">● LOCAL CHECK</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sms_text = st.text_area(
        "SMS message",
        key="sms_input",
        height=145,
        placeholder="Example: URGENT! Your account needs verification. Click the link now...",
        label_visibility="collapsed",
    )
    st.markdown(
        f'<div class="counter">{len(sms_text):,} characters</div>',
        unsafe_allow_html=True,
    )

    clear_col, analyse_col = st.columns([1, 1.45])
    with clear_col:
        st.button("Clear", on_click=clear_input, use_container_width=True)
    with analyse_col:
        analyse_clicked = st.button("Analyse Message", type="primary", use_container_width=True)

    if analyse_clicked:
        if not sms_text.strip():
            st.warning("Enter an SMS message before analysing.")
            st.session_state.result = None
        elif len(sms_text) > MAX_INPUT_LENGTH:
            st.warning(
                f"Please keep the message under {MAX_INPUT_LENGTH:,} characters "
                "for a fast local analysis."
            )
            st.session_state.result = None
        elif model_status != "ready":
            st.error("The model is unavailable. Resolve the startup error above.")
            st.session_state.result = None
        else:
            try:
                st.session_state.result = predict_message(sms_text, model=model)
            except (TypeError, ValueError) as error:
                st.warning(str(error))
                st.session_state.result = None
            except Exception as error:
                st.error(f"Prediction failed: {error}")
                st.session_state.result = None

    result = st.session_state.result
    if result:
        prediction = result["prediction"]
        is_spam = prediction == "SPAM"
        result_class = "spam" if is_spam else "genuine"
        title = "SPAM DETECTED" if is_spam else "CLASSIFIED AS GENUINE"
        copy = (
            "The model identified suspicious patterns. Do not share OTPs, passwords or banking credentials."
            if is_spam
            else "The model classified this message as genuine. GENUINE does not guarantee that the message is safe."
        )
        confidence_html = ""
        if result["confidence_supported"]:
            confidence_html = (
                f'<div class="confidence">Model confidence: '
                f'{result["confidence"] * 100:.1f}%</div>'
            )
        st.markdown(
            f"""
            <div class="result {result_class}">
              <div class="result-label">{title}</div>
              <div class="result-title">Predicted class: {prediction}</div>
              <div class="result-copy">{copy}</div>
              {confidence_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="examples">
      <div class="examples-title">Try an example</div>
      <div class="examples-copy">Choose one to populate the input. It will not run automatically.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

example_names = list(EXAMPLES)
for row_start in range(0, len(example_names), 2):
    row_names = example_names[row_start:row_start + 2]
    columns = st.columns(2)
    for column, name in zip(columns, row_names):
        with column:
            st.button(
                name,
                key=f"example_{name}",
                on_click=populate_example,
                args=(EXAMPLES[name],),
                use_container_width=True,
            )

st.markdown(
    """
    <div class="safety">
      <div>⚠</div>
      <div>
        <strong>AI predictions are not a guarantee of safety.</strong>
        <span>Never share OTPs, passwords or banking credentials through suspicious links.</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="footer">
      <div>
        <div>Built by <strong>Saurav Singh Mehta</strong></div>
      </div>
      <div class="tech">
        <span>Python</span><span>Machine Learning</span><span>NLP</span><span>TF-IDF</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
