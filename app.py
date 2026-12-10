"""
Personal Travel Chatbot (Streamlit + Puter.js + osunlp/TravelPlanner + XGBoost & Zero-Shot)
Features:
- User Login / Register (SQLite + PBKDF2) + First-Time Puter.js Login Onboarding Gate
- Expanded Left Streamlit Sidebar Menus (Chatbot, ML Metrics, CSV/Media Hub, Account, History)
- Latest Conversation Auto-Resume so users continue right where they left off
- Terminator T-800 HUD Input Console (Puter.js model selector, Vision/Media/CSV upload, Voice-to-Text)
- Viewport-locked PC layout (no outer scrolling on chat view; ONLY the Q&A thread scrolls)
- Light / Dark Mode switch synced across Streamlit shell and Terminator Puter.js UI
- Structured Table Outputs (Pros & Cons, Sickness & How to Deal With It, Itinerary, Budget, etc.)
- XGBoost + Zero-Shot Anti-Drift Engine monitoring Accuracy, Precision, Recall, and F1-Score
- Log Out & Delete Account controls
"""

from __future__ import annotations

import urllib.parse
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database as db
from bridge_server import issue_token_for_user, revoke_user_token, start_bridge_server
from ml_engine import TRAVEL_CATEGORIES, get_ml_engine

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="T-800 Personal Travel Chatbot",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _boot_services() -> Dict[str, Any]:
    db.init_db()
    engine = get_ml_engine()
    port = start_bridge_server(preferred_port=8599)
    return {"port": port, "engine": engine}


SERVICES = _boot_services()
BRIDGE_PORT: int = SERVICES["port"]
ML_ENGINE = SERVICES["engine"]


# ==================== SESSION STATE INITIALIZATION ====================
def _init_session() -> None:
    defaults = {
        "user_id": None,
        "theme": "dark",
        "nav_page": "💬 Travel Chatbot",
        "active_conv_id": None,
        "just_registered": False,
        "pending_prompt": "",
        "pending_format": "auto",
        "chat_nonce": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session()


def _current_user() -> Dict[str, Any] | None:
    uid = st.session_state.get("user_id")
    if uid is None:
        return None
    user = db.get_user_by_id(int(uid))
    if user is None:
        st.session_state["user_id"] = None
        return None
    # Keep theme synced with DB (e.g., if user clicked quick theme button inside iframe)
    st.session_state["theme"] = user["theme"]
    return user


# ==================== GLOBAL STREAMLIT THEME & VIEWPORT CSS ====================
def _inject_theme_css(theme: str, lock_viewport: bool) -> None:
    if theme == "light":
        app_bg = "#f2f5fa"
        sidebar_bg = "#e8eef7"
        card_bg = "#ffffff"
        text_color = "#141b29"
        muted_color = "#4b5c7a"
        border_color = "#c5d2e6"
        input_bg = "#ffffff"
        accent = "#dc143c"
        warn_bg = "#fff7e0"
        warn_border = "#eab308"
        warn_text = "#713f12"
    else:
        app_bg = "#0a0d14"
        sidebar_bg = "#0f1420"
        card_bg = "#141a28"
        text_color = "#edf2fb"
        muted_color = "#96a4c2"
        border_color = "#263148"
        input_bg = "#121725"
        accent = "#ff1e3c"
        warn_bg = "#2b210e"
        warn_border = "#ca8a04"
        warn_text = "#fde68a"

    viewport_lock_css = (
        """
        html, body, .stApp, [data-testid="stAppViewContainer"], section.main {
            height: 100vh !important;
            max-height: 100vh !important;
            overflow: hidden !important;
        }
        .block-container {
            padding: 2.85rem 0.45rem 0rem 0.45rem !important;
            max-width: 100% !important;
            height: 100vh !important;
            overflow: hidden !important;
        }
        footer, #MainMenu {
            visibility: hidden !important;
            height: 0 !important;
        }
        """
        if lock_viewport
        else """
        .block-container {
            padding-top: 3.6rem !important;
            padding-bottom: 2rem !important;
        }
        footer { visibility: hidden !important; }
        """
    )

    st.markdown(
        f"""
        <style>
        .stApp, [data-testid="stAppViewContainer"], section.main {{
            background-color: {app_bg} !important;
            color: {text_color} !important;
        }}
        [data-testid="stHeader"] {{
            background-color: {app_bg} !important;
            height: 2.75rem !important;
            border-bottom: 1px solid {border_color};
        }}
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg,
        [data-testid="collapsedControl"] svg {{
            color: {text_color} !important;
            fill: {text_color} !important;
        }}
        [data-testid="stAppDeployButton"] {{
            display: none !important;
        }}
        [data-testid="stAlert"] {{
            background-color: {warn_bg} !important;
            border: 1px solid {warn_border} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stAlert"] *, [data-testid="stAlert"] p {{
            color: {warn_text} !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {sidebar_bg} !important;
            border-right: 1px solid {border_color} !important;
        }}
        [data-testid="stSidebar"] * {{
            color: {text_color};
        }}
        .stMarkdown, .stMarkdown p, .stMarkdown li, label, h1, h2, h3, h4 {{
            color: {text_color} !important;
        }}
        .stCaption, small {{
            color: {muted_color} !important;
        }}
        .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {{
            background-color: {input_bg} !important;
            color: {text_color} !important;
            border-color: {border_color} !important;
        }}
        .stButton > button {{
            border-radius: 8px !important;
            border: 1px solid {border_color} !important;
            background-color: {card_bg} !important;
            color: {text_color} !important;
            font-weight: 600 !important;
            transition: border-color 0.15s ease, transform 0.1s ease;
        }}
        .stButton > button:hover {{
            border-color: {accent} !important;
            color: {accent} !important;
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #ff1e3c, #c80e28) !important;
            color: #ffffff !important;
            border: none !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            filter: brightness(1.08);
            color: #ffffff !important;
        }}
        [data-testid="stMetric"] {{
            background: {card_bg};
            border: 1px solid {border_color};
            border-radius: 12px;
            padding: 12px 14px;
        }}
        .auth-banner {{
            background: {card_bg};
            border: 1.5px solid {border_color};
            border-left: 5px solid {accent};
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 14px;
        }}
        .t800-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 0.8px;
            text-transform: uppercase;
            background: rgba(255, 30, 60, 0.16);
            color: {accent};
            border: 1px solid rgba(255, 30, 60, 0.35);
        }}
        .sidebar-profile {{
            background: {card_bg};
            border: 1px solid {border_color};
            border-radius: 10px;
            padding: 10px 12px;
            margin-bottom: 10px;
        }}
        {viewport_lock_css}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==================== LOGIN / REGISTER VIEW ====================
def _render_auth_screen() -> None:
    _inject_theme_css(st.session_state["theme"], lock_viewport=False)

    top_l, top_r = st.columns([5, 1])
    with top_r:
        is_light = st.toggle(
            "☀️ Light Mode",
            value=(st.session_state["theme"] == "light"),
            key="auth_theme_toggle",
        )
        new_theme = "light" if is_light else "dark"
        if new_theme != st.session_state["theme"]:
            st.session_state["theme"] = new_theme
            st.rerun()

    _, center, _ = st.columns([1.2, 2.2, 1.2])
    with center:
        st.markdown(
            """
            <div class="auth-banner">
              <span class="t800-badge">T-800 Travel AI · Puter.js + TravelPlanner</span>
              <h2 style="margin: 8px 0 4px;">✈️ Personal Travel Chatbot</h2>
              <p style="margin: 0; font-size: 14px; opacity: 0.85;">
                Sign in or create an account to save your latest travel conversations, analyze travel
                photos &amp; CSV itineraries with Puter.js, and use our XGBoost + Zero-Shot travel engine.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_login, tab_register = st.tabs(["🔐 Login", "📝 Register New Account"])

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                l_user = st.text_input("Username", placeholder="Enter your username")
                l_pass = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
                if submitted:
                    ok, msg, user = db.authenticate_user(l_user, l_pass)
                    if ok and user:
                        st.session_state["user_id"] = user["id"]
                        st.session_state["theme"] = user["theme"]
                        st.session_state["just_registered"] = False
                        latest_conv = db.get_latest_or_create_conversation(user["id"])
                        st.session_state["active_conv_id"] = int(latest_conv["id"])
                        st.toast(f"Welcome back, {user['username']}!", icon="✈️")
                        st.rerun()
                    else:
                        st.error(msg)

        with tab_register:
            with st.form("register_form", clear_on_submit=False):
                r_user = st.text_input(
                    "Choose Username",
                    placeholder="3-32 chars (letters, numbers, _ - .)",
                )
                r_pass = st.text_input(
                    "Create Password",
                    type="password",
                    placeholder="Minimum 6 characters",
                )
                r_confirm = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter password",
                )
                reg_submit = st.form_submit_button(
                    "Create Account", type="primary", use_container_width=True
                )
                if reg_submit:
                    if r_pass != r_confirm:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg, user = db.register_user(r_user, r_pass)
                        if ok and user:
                            st.session_state["user_id"] = user["id"]
                            st.session_state["theme"] = st.session_state["theme"]
                            db.set_user_theme(user["id"], st.session_state["theme"])
                            st.session_state["just_registered"] = True
                            first_conv = db.create_conversation(user["id"], "Travel Planning Session")
                            st.session_state["active_conv_id"] = int(first_conv["id"])
                            st.toast(
                                "Account created! Please sign in to your Puter.js account first.",
                                icon="🔔",
                            )
                            st.rerun()
                        else:
                            st.error(msg)


# ==================== FIRST-TIME PUTER.JS ONBOARDING GATE ====================
def _render_puter_onboarding_gate(user: Dict[str, Any]) -> None:
    _inject_theme_css(user["theme"], lock_viewport=False)

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-profile">
              <strong>👤 {user['username']}</strong><br>
              <small>Status: ⏳ Awaiting Puter.js Login</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
        is_light = st.toggle(
            "☀️ Light Mode",
            value=(user["theme"] == "light"),
            key="gate_theme_toggle",
        )
        new_t = "light" if is_light else "dark"
        if new_t != user["theme"]:
            db.set_user_theme(user["id"], new_t)
            st.session_state["theme"] = new_t
            st.rerun()

        st.divider()
        if st.button("🚪 Log Out", use_container_width=True):
            revoke_user_token(user["id"])
            st.session_state["user_id"] = None
            st.session_state["active_conv_id"] = None
            st.rerun()

    _, center, _ = st.columns([0.8, 2.8, 0.8])
    with center:
        st.warning(
            "🔔 **First-Time Registration Notice:** Before accessing the Personal Travel Chatbot, "
            "you must **sign in to your Puter.js account** first. Puter.js powers the AI models, "
            "image/media vision reading, and voice transcription directly from your account."
        )

        token = issue_token_for_user(user["id"])
        gate_url = (
            f"http://127.0.0.1:{BRIDGE_PORT}/puter-gate"
            f"?token={urllib.parse.quote(token)}&theme={urllib.parse.quote(user['theme'])}"
        )
        st.markdown(
            f"""
            <iframe
              src="{gate_url}"
              style="width:100%; height:210px; border:none; border-radius:14px; overflow:hidden;"
              allow="clipboard-write"
            ></iframe>
            """,
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns([2, 1])
        with col_a:
            if st.button(
                "✅ I Signed In to Puter.js — Enter Travel Chatbot",
                type="primary",
                use_container_width=True,
            ):
                refreshed = db.get_user_by_id(user["id"])
                if refreshed and refreshed["puter_linked"]:
                    st.session_state["just_registered"] = False
                    st.toast("Puter.js verified! Entering Travel Chatbot...", icon="🚀")
                    st.rerun()
                else:
                    st.error(
                        "Puter.js login has not been verified yet. Please click the red "
                        "'Sign In / Create Puter.js Account' button above and finish signing in."
                    )
        with col_b:
            if st.button("🔄 Refresh Status", use_container_width=True):
                st.rerun()


# ==================== SIDEBAR CHATBOT MENUS ====================
def _render_sidebar(user: Dict[str, Any]) -> None:
    with st.sidebar:
        puter_label = (
            f"🟢 Puter.js: @{user['puter_username']}"
            if user.get("puter_username")
            else "🟢 Puter.js: Linked"
        )
        st.markdown(
            f"""
            <div class="sidebar-profile">
              <span class="t800-badge">T-800 Travel AI</span>
              <div style="margin-top:6px; font-weight:700; font-size:15px;">👤 {user['username']}</div>
              <div style="font-size:12px; opacity:0.85;">{puter_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Light / Dark Mode Switch
        is_light = st.toggle(
            "☀️ Light Mode (Switch Background)",
            value=(user["theme"] == "light"),
            key="sidebar_theme_toggle",
        )
        target_theme = "light" if is_light else "dark"
        if target_theme != user["theme"]:
            db.set_user_theme(user["id"], target_theme)
            st.session_state["theme"] = target_theme
            st.rerun()

        st.markdown("### 🧭 Chatbot Menus")
        nav_options = [
            "💬 Travel Chatbot",
            "📊 ML Engine (XGBoost & Zero-Shot)",
            "🗂️ Travel CSV & Media Hub",
            "⚙️ Account & Security",
        ]
        current_idx = (
            nav_options.index(st.session_state["nav_page"])
            if st.session_state["nav_page"] in nav_options
            else 0
        )
        chosen = st.radio(
            "Navigation",
            options=nav_options,
            index=current_idx,
            label_visibility="collapsed",
        )
        if chosen != st.session_state["nav_page"]:
            st.session_state["nav_page"] = chosen
            st.rerun()

        st.divider()

        # Latest Conversations Section (Continue where you left off)
        st.markdown("### 📜 Latest Conversations")
        if st.button("➕ New Travel Chat", type="primary", use_container_width=True):
            new_conv = db.create_conversation(user["id"], "New Travel Chat")
            st.session_state["active_conv_id"] = int(new_conv["id"])
            st.session_state["nav_page"] = "💬 Travel Chatbot"
            st.session_state["pending_prompt"] = ""
            st.session_state["chat_nonce"] += 1
            st.rerun()

        convs = db.get_user_conversations(user["id"])
        active_id = st.session_state.get("active_conv_id")
        if not convs:
            c = db.get_latest_or_create_conversation(user["id"])
            st.session_state["active_conv_id"] = int(c["id"])
            convs = db.get_user_conversations(user["id"])
            active_id = int(c["id"])

        for idx, conv in enumerate(convs[:10]):
            cid = int(conv["id"])
            is_active = cid == active_id
            prefix = "🔴 " if is_active else "💬 "
            short_title = str(conv["title"])
            if len(short_title) > 26:
                short_title = short_title[:25] + "…"
            badge = f" ({conv.get('message_count', 0)})"
            c_btn, c_del = st.columns([5, 1])
            with c_btn:
                if st.button(
                    f"{prefix}{short_title}{badge}",
                    key=f"conv_sel_{cid}",
                    use_container_width=True,
                    help=f"Updated: {conv['updated_at']} UTC",
                ):
                    st.session_state["active_conv_id"] = cid
                    db.set_last_conversation(user["id"], cid)
                    st.session_state["nav_page"] = "💬 Travel Chatbot"
                    st.session_state["pending_prompt"] = ""
                    st.session_state["chat_nonce"] += 1
                    st.rerun()
            with c_del:
                if st.button("🗑️", key=f"conv_del_{cid}", help="Delete conversation"):
                    db.delete_conversation(user["id"], cid)
                    nxt = db.get_latest_or_create_conversation(user["id"])
                    st.session_state["active_conv_id"] = int(nxt["id"])
                    st.session_state["chat_nonce"] += 1
                    st.rerun()

        st.divider()

        # Quick Travel Table Generators
        with st.expander("⚡ Quick Table Templates", expanded=False):
            templates = [
                (
                    "⚖️ Pros & Cons Table",
                    "Compare the pros and cons of visiting Japan vs Thailand for a 7-day vacation in a clear table.",
                    "pros_cons",
                ),
                (
                    "🩺 Travel Sickness Table",
                    "Create a complete table of common travel sicknesses (motion sickness, traveler's diarrhea, altitude sickness, jet lag, heat exhaustion) and how to deal with each.",
                    "sickness",
                ),
                (
                    "🗺️ 5-Day Itinerary Table",
                    "Plan a 5-day trip to Tokyo for 2 people on a $2500 budget as a day-by-day itinerary table.",
                    "itinerary",
                ),
                (
                    "💰 Budget Breakdown Table",
                    "Break down a 5-day travel budget for Paris comparing budget, mid-range, and luxury tiers in a table.",
                    "budget",
                ),
            ]
            for label, prompt_txt, fmt in templates:
                if st.button(label, use_container_width=True):
                    st.session_state["nav_page"] = "💬 Travel Chatbot"
                    st.session_state["pending_prompt"] = prompt_txt
                    st.session_state["pending_format"] = fmt
                    st.session_state["chat_nonce"] += 1
                    st.rerun()

        st.divider()

        # Account Footer (Log Out & Delete Account shortcut)
        col_out, col_acc = st.columns(2)
        with col_out:
            if st.button("🚪 Log Out", use_container_width=True):
                revoke_user_token(user["id"])
                st.session_state["user_id"] = None
                st.session_state["active_conv_id"] = None
                st.session_state["pending_prompt"] = ""
                st.rerun()
        with col_acc:
            if st.button("🗑️ Account", use_container_width=True, help="Manage or delete account"):
                st.session_state["nav_page"] = "⚙️ Account & Security"
                st.rerun()


# ==================== PAGE 1: VIEWPORT-LOCKED TRAVEL CHATBOT ====================
def _render_chatbot_page(user: Dict[str, Any]) -> None:
    _inject_theme_css(user["theme"], lock_viewport=True)

    conv_id = st.session_state.get("active_conv_id")
    if conv_id is None or db.get_conversation_by_id(user["id"], int(conv_id)) is None:
        latest = db.get_latest_or_create_conversation(user["id"])
        conv_id = int(latest["id"])
        st.session_state["active_conv_id"] = conv_id

    token = issue_token_for_user(user["id"])
    pending_prompt = st.session_state.pop("pending_prompt", "")
    pending_format = st.session_state.get("pending_format", "auto")
    st.session_state["pending_format"] = "auto"

    query_params = urllib.parse.urlencode(
        {
            "token": token,
            "conv": str(conv_id),
            "theme": user["theme"],
            "prompt": pending_prompt,
            "fmt": pending_format,
            "v": str(st.session_state.get("chat_nonce", 0)),
        }
    )
    chat_url = f"http://127.0.0.1:{BRIDGE_PORT}/chat?{query_params}"

    # Real origin iframe with microphone permission enabled for Voice Recognition!
    st.markdown(
        f"""
        <iframe
          src="{chat_url}"
          style="width:100%; height:calc(100vh - 3.05rem); border:none; border-radius:10px; display:block;"
          allow="microphone *; clipboard-write *; autoplay *"
        ></iframe>
        """,
        unsafe_allow_html=True,
    )


# ==================== PAGE 2: ML ENGINE (XGBOOST + ZERO-SHOT) ====================
def _render_ml_page(user: Dict[str, Any]) -> None:
    _inject_theme_css(user["theme"], lock_viewport=False)
    st.title("📊 ML Engine: XGBoost + Zero-Shot Anti-Drift Monitor")
    st.caption(
        "Dataset: osunlp/TravelPlanner · Stacked Zero-Shot + XGBoost Classifier with "
        "Stratified Cross-Validation and Champion-Challenger Drift Protection."
    )

    metrics = ML_ENGINE.metrics or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy (CV)", f"{metrics.get('accuracy', 0.0) * 100:.2f}%")
    c2.metric("Precision (Weighted)", f"{metrics.get('precision_weighted', 0.0) * 100:.2f}%")
    c3.metric("Recall (Weighted)", f"{metrics.get('recall_weighted', 0.0) * 100:.2f}%")
    c4.metric("F1-Score (Weighted)", f"{metrics.get('f1_weighted', 0.0) * 100:.2f}%")

    st.info(
        f"**Drift Guard Status:** {ML_ENGINE.drift_status}  |  "
        f"**Active Dataset:** {ML_ENGINE.dataset_source} ({metrics.get('num_samples', 0)} samples, "
        f"{metrics.get('cv_folds', 5)}-fold Stratified CV)  |  "
        f"**Backends:** {metrics.get('xgboost_backend', 'XGBoost')} + {metrics.get('zero_shot_backend', 'Zero-Shot')}"
    )

    # Controls row
    ctrl1, ctrl2, ctrl3 = st.columns(3)
    with ctrl1:
        st.subheader("🤗 Sync Hugging Face TravelPlanner")
        hf_split = st.selectbox("Split", ["train", "validation"], index=0)
        hf_rows = st.slider("Rows to pull & Zero-Shot label", 20, 150, 60, step=10)
        if st.button("Download & Train osunlp/TravelPlanner", type="primary", use_container_width=True):
            with st.spinner("Downloading osunlp/TravelPlanner and running Zero-Shot + XGBoost CV..."):
                ok, msg, _ = ML_ENGINE.sync_huggingface_travelplanner(
                    split=hf_split, max_rows=int(hf_rows)
                )
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    with ctrl2:
        st.subheader("🧠 Zero-Shot Mode")
        st.write(f"Current: **{ML_ENGINE.zero_shot.model_name}**")
        if ML_ENGINE.zero_shot.mode == "semantic":
            if st.button("Enable HuggingFace NLI Transformer Zero-Shot", use_container_width=True):
                with st.spinner("Loading valhalla/distilbart-mnli-12-3 (first run downloads model)..."):
                    ok, msg = ML_ENGINE.zero_shot.enable_transformer_mode()
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.warning(msg)
        else:
            if st.button("Switch Back to Fast Semantic Zero-Shot", use_container_width=True):
                ML_ENGINE.zero_shot.disable_transformer_mode()
                st.rerun()

        if st.button("Re-evaluate XGBoost (Stratified CV)", use_container_width=True):
            res = ML_ENGINE.train_and_evaluate(force_promote=True, reason="Manual CV Evaluation")
            st.success(res["drift_status"])
            st.rerun()

    with ctrl3:
        st.subheader("🛡️ Anti-Drift Feedback Calibration")
        fb_rows = db.get_feedback_rows(limit=200)
        st.write(f"Logged user feedback entries: **{len(fb_rows)}**")
        if st.button("Calibrate Model with Feedback (Drift-Guarded)", use_container_width=True):
            res = ML_ENGINE.incorporate_feedback(fb_rows, force_promote=False)
            if res["promoted"]:
                st.success(res["drift_status"])
            else:
                st.warning(res["drift_status"])
            st.rerun()

    st.divider()

    # Visualizations: Per-Class Precision/Recall/F1 + Confusion Matrix
    plotly_template = "plotly_white" if user["theme"] == "light" else "plotly_dark"
    viz_l, viz_r = st.columns(2)

    with viz_l:
        st.subheader("Per-Class Precision, Recall & F1-Score")
        report = metrics.get("per_class_report", {})
        rows_cls = []
        for cls_name in metrics.get("classes", []):
            if cls_name in report:
                rows_cls.append(
                    {
                        "Category": cls_name,
                        "Precision": round(report[cls_name]["precision"] * 100, 1),
                        "Recall": round(report[cls_name]["recall"] * 100, 1),
                        "F1-Score": round(report[cls_name]["f1-score"] * 100, 1),
                        "Support": int(report[cls_name]["support"]),
                    }
                )
        if rows_cls:
            df_cls = pd.DataFrame(rows_cls)
            df_melt = df_cls.melt(
                id_vars=["Category"],
                value_vars=["Precision", "Recall", "F1-Score"],
                var_name="Metric",
                value_name="Score (%)",
            )
            fig_bar = px.bar(
                df_melt,
                x="Score (%)",
                y="Category",
                color="Metric",
                barmode="group",
                orientation="h",
                template=plotly_template,
                color_discrete_sequence=["#ff1e3c", "#38bdf8", "#22c55e"],
            )
            fig_bar.update_layout(height=400, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_bar, use_container_width=True)

    with viz_r:
        st.subheader("Confusion Matrix (Stratified CV)")
        cm = metrics.get("confusion_matrix", [])
        classes = metrics.get("classes", [])
        if cm and classes:
            short_labels = [c.split("&")[0].strip()[:18] for c in classes]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=short_labels,
                    y=short_labels,
                    text=cm,
                    texttemplate="%{text}",
                    colorscale="Reds",
                )
            )
            fig_cm.update_layout(
                template=plotly_template,
                xaxis_title="Predicted",
                yaxis_title="Actual",
                height=400,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_cm, use_container_width=True)

    # Metric History over Training Rounds
    if ML_ENGINE.metric_history:
        st.subheader("Anti-Drift Quality Trend Across Training Rounds")
        df_hist = pd.DataFrame(ML_ENGINE.metric_history)
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

    # Interactive Query Classifier Sandbox
    st.divider()
    st.subheader("🔎 Live XGBoost + Zero-Shot Query Inspector")
    test_q = st.text_input(
        "Test any travel query to inspect ensemble intent, confidence, and table schema:",
        value="What are the pros and cons of Bali vs Phuket and how do I deal with Bali belly?",
    )
    if st.button("Inspect Query"):
        res = ML_ENGINE.analyze_query(test_q)
        st.success(
            f"**Predicted Intent:** {res['intent']} ({res['confidence']*100:.1f}% confidence)  |  "
            f"**Auto Table:** {res['table_label']}"
        )
        st.dataframe(pd.DataFrame(res["top_predictions"]), use_container_width=True, hide_index=True)


# ==================== PAGE 3: TRAVEL CSV & MEDIA HUB ====================
def _render_csv_hub_page(user: Dict[str, Any]) -> None:
    _inject_theme_css(user["theme"], lock_viewport=False)
    st.title("🗂️ Travel CSV & Related Media Hub")
    st.caption(
        "Upload your TravelPlanner or custom travel .csv files and related photos/media. "
        "Uploaded CSVs are immediately indexed for the Terminator chatbot AND can train XGBoost via Drift Guard."
    )

    col_up, col_img = st.columns(2)
    with col_up:
        uploaded_csv = st.file_uploader("Upload Travel CSV (.csv)", type=["csv"])
        retrain_chk = st.checkbox(
            "Also train XGBoost + Zero-Shot on this CSV (Drift-Guarded)", value=False
        )
    with col_img:
        uploaded_media = st.file_uploader(
            "Upload Related Photos / Media (linked to CSV filenames)",
            type=["png", "jpg", "jpeg", "webp", "gif"],
            accept_multiple_files=True,
        )

    if uploaded_csv is not None:
        csv_text = uploaded_csv.getvalue().decode("utf-8", errors="replace")
        media_names = [f.name for f in (uploaded_media or [])]
        if st.button("Process & Index CSV for Chatbot", type="primary"):
            try:
                summary = ML_ENGINE.ingest_uploaded_csv(
                    csv_text=csv_text,
                    filename=uploaded_csv.name,
                    retrain=retrain_chk,
                    related_media_names=media_names,
                )
                st.success(
                    f"Indexed **{summary['filename']}** ({summary['rows']} rows, "
                    f"{len(summary['columns'])} columns) for Puter.js Travel Chatbot!"
                )
                if summary.get("media_matches"):
                    st.info(
                        f"Matched **{len(summary['media_matches'])}** CSV rows referencing your uploaded media!"
                    )
                    st.json(summary["media_matches"])
                if summary.get("retrain_result"):
                    rr = summary["retrain_result"]
                    if rr["promoted"]:
                        st.success(f"XGBoost Retrained: {rr['drift_status']}")
                    else:
                        st.warning(rr["drift_status"])
            except Exception as exc:
                st.error(f"Could not parse CSV: {exc}")

    if uploaded_media:
        st.subheader("Uploaded Travel Media Preview")
        cols = st.columns(min(4, len(uploaded_media)))
        for idx, f in enumerate(uploaded_media):
            with cols[idx % len(cols)]:
                st.image(f, caption=f.name, use_container_width=True)

    st.divider()
    st.subheader(f"Active TravelPlanner Knowledge Base ({len(ML_ENGINE.df)} rows)")
    st.dataframe(
        ML_ENGINE.df[["idx", "org", "dest", "days", "budget", "category", "query"]],
        use_container_width=True,
        hide_index=True,
    )

    csv_download = ML_ENGINE.df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Current TravelPlanner CSV",
        data=csv_download,
        file_name="travelplanner_dataset.csv",
        mime="text/csv",
    )


# ==================== PAGE 4: ACCOUNT & SECURITY (LOGOUT & DELETE) ====================
def _render_account_page(user: Dict[str, Any]) -> None:
    _inject_theme_css(user["theme"], lock_viewport=False)
    st.title("⚙️ Account & Security")

    col_info, col_puter = st.columns(2)
    with col_info:
        st.subheader("👤 Profile Overview")
        convs = db.get_user_conversations(user["id"])
        st.write(f"- **Username:** `{user['username']}`")
        st.write(f"- **Registered:** `{user['created_at']} UTC`")
        st.write(f"- **Saved Conversations:** `{len(convs)}`")
        st.write(f"- **Theme Preference:** `{user['theme'].title()}`")
        st.write(
            f"- **Puter.js Account:** `{user['puter_username'] or 'Linked'}`"
            if user["puter_linked"]
            else "- **Puter.js Account:** Not Linked"
        )

        st.markdown("#### Session Control")
        if st.button("🚪 Log Out Now", type="primary", use_container_width=True):
            revoke_user_token(user["id"])
            st.session_state["user_id"] = None
            st.session_state["active_conv_id"] = None
            st.toast("You have been logged out.", icon="👋")
            st.rerun()

    with col_puter:
        st.subheader("🔗 Reconnect / Switch Puter.js Account")
        token = issue_token_for_user(user["id"])
        gate_url = (
            f"http://127.0.0.1:{BRIDGE_PORT}/puter-gate"
            f"?token={urllib.parse.quote(token)}&theme={urllib.parse.quote(user['theme'])}"
        )
        st.markdown(
            f"""
            <iframe
              src="{gate_url}"
              style="width:100%; height:205px; border:none; border-radius:14px; overflow:hidden;"
              allow="clipboard-write"
            ></iframe>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("🗑️ Danger Zone — Delete Account")
    st.warning(
        "Deleting your account will permanently erase your login credentials, all saved travel "
        "conversations, messages, and feedback history. This action cannot be undone."
    )
    with st.form("delete_account_form"):
        confirm_pw = st.text_input(
            "Enter your current password to confirm account deletion:",
            type="password",
        )
        confirm_chk = st.checkbox("I understand my account and all saved chats will be permanently deleted.")
        del_submit = st.form_submit_button("Permanently Delete My Account", type="primary")
        if del_submit:
            if not confirm_chk:
                st.error("Please tick the confirmation checkbox first.")
            else:
                ok, msg = db.delete_user_account(user["id"], confirm_pw)
                if ok:
                    revoke_user_token(user["id"])
                    st.session_state["user_id"] = None
                    st.session_state["active_conv_id"] = None
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)


# ==================== MAIN ROUTER ====================
def main() -> None:
    user = _current_user()
    if user is None:
        _render_auth_screen()
        return

    # First-time registration Puter.js login notification gate
    if not user["puter_linked"]:
        _render_puter_onboarding_gate(user)
        return

    # Ensure latest conversation is selected so user continues where they left off
    if st.session_state.get("active_conv_id") is None:
        latest = db.get_latest_or_create_conversation(user["id"])
        st.session_state["active_conv_id"] = int(latest["id"])

    _render_sidebar(user)

    page = st.session_state.get("nav_page", "💬 Travel Chatbot")
    if page == "💬 Travel Chatbot":
        _render_chatbot_page(user)
    elif page == "📊 ML Engine (XGBoost & Zero-Shot)":
        _render_ml_page(user)
    elif page == "🗂️ Travel CSV & Media Hub":
        _render_csv_hub_page(user)
    elif page == "⚙️ Account & Security":
        _render_account_page(user)
    else:
        _render_chatbot_page(user)


if __name__ == "__main__":
    main()
