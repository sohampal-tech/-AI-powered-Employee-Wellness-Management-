import os
import re
import calendar
import io
from datetime import date, datetime
import requests
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from db import (
    init_db, save_mood_log, save_manual_mood, MOOD_LABELS,
    get_mood_logs_for_month, get_user_mood_history,
    get_all_employee_mood_logs, get_latest_mood_per_employee
)
from auth import (
    make_token, read_token, get_user, username_taken, create_user,
    verify_user, set_password, check_pw, new_otp, save_otp, check_otp
)
from email_utils import send_otp
from nlp_pipeline import (
    process_employee_feedback, wellness_chat_reply,
    get_facial_emotion_suggestions,
    AVAILABLE_FACIAL_CHART_TYPES,
    AVAILABLE_FACIAL_SORT_OPTIONS,
    SORTING_EXPLANATIONS,
    CHART_EXPLANATIONS,
    COACHING_TRACKS,
    get_wellness_chat_followups
)

st.set_page_config(page_title="MoodMentor | Emotion AI", page_icon="🧠", layout="wide")

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# --- Theme Palette ---
PRIMARY_PURPLE = "#6C5CE7"
PRIMARY_PURPLE_DARK = "#5A49E0"
ACCENT_PURPLE_LIGHT = "#F3F0FF"
TEXT_MAIN = "#1E1E2F"
TEXT_MUTED = "#6C757D"
BG_LIGHT = "#FAF9FE"

MOOD_STYLE = {
    "Amazing": {"emoji": "😄", "color": "#00B894"},
    "Happy":   {"emoji": "😃", "color": "#0984E3"},
    "Normal":  {"emoji": "🙂", "color": "#6C5CE7"},
    "Neutral": {"emoji": "🙂", "color": "#6C5CE7"},
    "Sad":     {"emoji": "😟", "color": "#FD79A8"},
    "Angry":   {"emoji": "😠", "color": "#D63031"},
    "Very Happy": {"emoji": "😁", "color": "#00B894"},
    "Anxious/Fearful": {"emoji": "😰", "color": "#E17055"},
}

def style_for(label):
    return MOOD_STYLE.get(label, {"emoji": "⚪", "color": "#A4B0BE"})

MOOD_TO_NUM = {
    "Amazing": 2, "Happy": 1, "Normal": 0, "Neutral": 0,
    "Sad": -1, "Angry": -2, "Very Happy": 2, "Anxious/Fearful": -1
}

def clean_html(html_str):
    """Removes leading/trailing spaces per line so Streamlit doesn't render code blocks."""
    return "".join(line.strip() for line in html_str.splitlines())

def inject_css():
    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', sans-serif;
        }}

        .stApp {{ background: {BG_LIGHT}; }}
        #MainMenu, footer {{visibility: hidden;}}

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {{
            background: #ffffff;
            border-right: 1px solid #EAE6FA;
        }}
        section[data-testid="stSidebar"] .stRadio > label {{
            font-weight: 700; color: {TEXT_MAIN};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            padding: 12px 16px; border-radius: 12px; margin-bottom: 6px;
            transition: all 0.2s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: {ACCENT_PURPLE_LIGHT};
            color: {PRIMARY_PURPLE};
        }}

        /* Modern Cards */
        .mm-card {{
            background: #ffffff;
            border-radius: 20px;
            padding: 32px;
            border: 1px solid #EAE6FA;
            box-shadow: 0 10px 30px rgba(108, 92, 231, 0.05);
            margin-bottom: 20px;
        }}

        /* Dedicated Auth Card Container */
        .auth-container-card {{
            background: #ffffff;
            border-radius: 20px;
            padding: 32px;
            border: 1px solid #E2E8F0;
            box-shadow: 0 8px 30px rgba(108, 92, 231, 0.06);
            margin-bottom: 20px;
        }}

        /* Metric tiles */
        .mm-metric {{
            background: #ffffff; border-radius: 18px; padding: 20px;
            border: 1px solid #EAE6FA; text-align: left;
            box-shadow: 0 4px 20px rgba(0,0,0,0.02);
            transition: transform 0.2s;
        }}
        .mm-metric:hover {{ transform: translateY(-2px); }}
        .mm-metric .mm-label {{ color: {TEXT_MUTED}; font-size: 13px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }}
        .mm-metric .mm-value {{ font-size: 30px; font-weight: 800; color: {TEXT_MAIN}; margin-top: 6px; }}
        .mm-metric .mm-sub {{ font-size: 13px; color: {PRIMARY_PURPLE}; font-weight: 600; margin-top: 4px; }}

        /* Header Bar */
        .mm-header {{
            display:flex; justify-content:space-between; align-items:center;
            padding-bottom: 12px; margin-bottom: 20px;
        }}
        .mm-header h2 {{ margin: 0; color:{TEXT_MAIN}; font-weight: 800; font-size: 32px; }}
        .mm-header p {{ margin-top: 4px; color:{TEXT_MUTED}; font-size: 15px; }}

        /* Buttons & Form Submit Buttons */
        div.stButton > button, .stFormSubmitButton > button {{
            border-radius: 30px; font-weight: 700; padding: 10px 24px;
            border: none; transition: all 0.3s ease;
        }}
        div.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
        div.stFormSubmitButton > button {{
            background: {PRIMARY_PURPLE} !important;
            color: #ffffff !important;
            border-color: {PRIMARY_PURPLE} !important;
            box-shadow: 0 8px 20px rgba(108, 92, 231, 0.3) !important;
        }}
        div.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover,
        div.stFormSubmitButton > button:hover {{
            background: {PRIMARY_PURPLE_DARK} !important;
            border-color: {PRIMARY_PURPLE_DARK} !important;
            box-shadow: 0 10px 25px rgba(108, 92, 231, 0.4) !important;
            transform: translateY(-1px);
        }}

        /* Hero Section Styling */
        .hero-title {{
            font-size: 52px; font-weight: 800; line-height: 1.15; color: {TEXT_MAIN};
            margin-bottom: 20px;
        }}
        .hero-title span {{
            color: {PRIMARY_PURPLE};
        }}
        .hero-sub {{
            font-size: 17px; color: {TEXT_MUTED}; line-height: 1.6; margin-bottom: 30px;
        }}

        /* Dark Live Stream Emotion Container */
        .ai-preview-card {{
            background: #2B2D3A; border-radius: 20px; padding: 22px; color: #ffffff;
            box-shadow: 0 20px 40px rgba(0,0,0,0.15); border: 1px solid #3F3F56;
            margin-bottom: 20px;
        }}
        .ai-bar-label {{ font-size: 13px; color: #E0E0E0; font-weight: 600; margin-bottom: 4px; }}
        .ai-bar-bg {{ background: #3E4153; border-radius: 10px; height: 10px; width: 100%; margin-bottom: 16px; overflow: hidden; }}
        .ai-bar-fill {{ height: 100%; border-radius: 10px; }}

        /* Face Tracker Container */
        .face-tracker-card {{
            position: relative; width: 100%; border-radius: 16px; overflow: hidden;
            box-shadow: 0 12px 30px rgba(0,0,0,0.12); background: #000;
        }}
        .face-tracker-img {{
            width: 100%; height: 380px; object-fit: cover; object-position: center 10%; display: block;
        }}
        .face-bounding-box {{
            position: absolute; top: 22%; left: 47%; width: 22%; height: 48%;
            border: 4px solid #7000FF; box-shadow: 0 0 16px rgba(112, 0, 255, 0.8);
            border-radius: 4px; pointer-events: none;
        }}

        /* Real Human Face Photo Rapid Animation */
        .animated-face-wrapper {{ text-align: center; padding: 10px; }}
        .animated-hero-head {{ font-size: 32px; font-weight: 800; color: #1E1E2F; line-height: 1.25; margin-bottom: 12px; }}
        .animated-hero-head span {{ font-style: italic; color: {PRIMARY_PURPLE}; }}
        .animated-hero-sub {{ font-size: 14px; color: #6C757D; line-height: 1.6; margin-bottom: 24px; }}

        .exact-human-stage {{
            position: relative; width: 260px; height: 260px; margin: 0 auto;
            background: #6C5CE7; border-radius: 50%; display: flex; align-items: center;
            justify-content: center; box-shadow: 0 12px 35px rgba(108, 92, 231, 0.3); overflow: visible;
        }}

        @keyframes fadeImage1 {{ 0%, 22% {{ opacity: 1; }} 25%, 100% {{ opacity: 0; }} }}
        @keyframes fadeImage2 {{ 0%, 22% {{ opacity: 0; }} 25%, 47% {{ opacity: 1; }} 50%, 100% {{ opacity: 0; }} }}
        @keyframes fadeImage3 {{ 0%, 47% {{ opacity: 0; }} 50%, 72% {{ opacity: 1; }} 75%, 100% {{ opacity: 0; }} }}
        @keyframes fadeImage4 {{ 0%, 72% {{ opacity: 0; }} 75%, 97% {{ opacity: 1; }} 100% {{ opacity: 0; }} }}
        @keyframes cycleBadgeColorText {{
            0%, 22% {{ content: "Angry"; background: #D63031; }}
            25%, 47% {{ content: "Neutral"; background: #6C5CE7; }}
            50%, 72% {{ content: "Happy"; background: #00B894; }}
            75%, 97% {{ content: "Sad"; background: #FD79A8; }}
        }}

        .human-img-layer {{
            position: absolute; width: 200px; height: 200px; border-radius: 50%;
            object-fit: cover; top: 30px; left: 30px; transition: opacity 0.2s ease-in-out;
        }}
        .human-img-1 {{ animation: fadeImage1 4s infinite; }}
        .human-img-2 {{ animation: fadeImage2 4s infinite; }}
        .human-img-3 {{ animation: fadeImage3 4s infinite; }}
        .human-img-4 {{ animation: fadeImage4 4s infinite; }}

        .exact-hud-box {{
            position: absolute; top: 10%; left: 16%; width: 68%; height: 80%;
            border: 3.5px solid #ffffff; box-shadow: 0 0 18px rgba(255, 255, 255, 0.95);
            border-radius: 16px; pointer-events: none; z-index: 10;
        }}
        .exact-emotion-badge::after {{
            content: "Angry"; position: absolute; top: -15px; left: 50%; transform: translateX(-50%);
            color: #ffffff; font-size: 13px; font-weight: 800; padding: 4px 16px; border-radius: 14px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.18); animation: cycleBadgeColorText 4s infinite;
        }}

        .floating-emoji-sidebar {{
            position: absolute; left: -40px; top: 30px; display: flex; flex-direction: column; gap: 12px; z-index: 5;
        }}
        .floating-pill {{
            width: 38px; height: 38px; background: #ffffff; border-radius: 50%;
            display: flex; align-items: center; justify-content: center; font-size: 20px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }}

        .section-heading {{ font-size: 40px; font-weight: 800; color: #000000; margin-bottom: 12px; text-align: center; }}
        .section-subheading {{ font-size: 16px; color: #555555; text-align: center; max-width: 800px; margin: 0 auto 36px auto; line-height: 1.6; }}

        .how-it-works-row {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; margin-bottom: 40px; }}
        .step-card-exact {{ background: #F8F9FC; border-radius: 16px; padding: 30px 24px; border: 1px solid #E2E8F0; flex: 1; min-height: 220px; display: flex; flex-direction: column; justify-content: flex-start; }}
        .step-badge {{ display: inline-block; background: #2563EB; color: white; font-weight: 700; font-size: 12px; padding: 3px 10px; border-radius: 6px; width: fit-content; margin-bottom: 20px; }}
        .step-title-exact {{ font-size: 26px; font-weight: 700; color: #000000; margin-bottom: 12px; }}
        .step-desc-exact {{ font-size: 15px; color: #4A5568; line-height: 1.6; }}
        .step-arrow {{ font-size: 24px; color: #718096; font-weight: 300; padding: 0 4px; }}

        .safe-side-card {{ background: #ffffff; border-radius: 20px; padding: 32px; border: 1px solid #EAE6FA; box-shadow: 0 10px 30px rgba(108, 92, 231, 0.05); height: 380px; display: flex; flex-direction: column; justify-content: center; }}
        .safe-title {{ font-size: 36px; font-weight: 800; color: {TEXT_MAIN}; margin-bottom: 16px; line-height: 1.2; }}
        .safe-desc {{ font-size: 14.5px; color: #4B5563; line-height: 1.7; }}

        .social-btn {{
            display: inline-flex; align-items: center; justify-content: center; width: 46px; height: 46px;
            border-radius: 50%; background: #2563EB; color: white; font-weight: 800; font-size: 18px;
            text-decoration: none; margin: 0 8px; box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3); transition: transform 0.2s ease;
        }}
        .social-btn:hover {{ transform: translateY(-3px); }}

        /* Interactive Breath Pacer Keyframes */
        @keyframes pacerBox {{
            0%, 100% {{ transform: scale(0.85); background: #6C5CE7; box-shadow: 0 0 25px rgba(108, 92, 231, 0.35); }}
            25% {{ transform: scale(1.18); background: #00B894; box-shadow: 0 0 45px rgba(0, 184, 148, 0.65); }}
            50% {{ transform: scale(1.18); background: #0984E3; box-shadow: 0 0 40px rgba(9, 132, 227, 0.55); }}
            75% {{ transform: scale(0.85); background: #A29BFE; box-shadow: 0 0 25px rgba(162, 155, 254, 0.45); }}
        }}
        @keyframes pacer478 {{
            0% {{ transform: scale(0.85); background: #6C5CE7; box-shadow: 0 0 25px rgba(108, 92, 231, 0.35); }}
            21% {{ transform: scale(1.22); background: #00B894; box-shadow: 0 0 50px rgba(0, 184, 148, 0.7); }}
            58% {{ transform: scale(1.22); background: #0984E3; box-shadow: 0 0 45px rgba(9, 132, 227, 0.6); }}
            100% {{ transform: scale(0.85); background: #6C5CE7; box-shadow: 0 0 25px rgba(108, 92, 231, 0.35); }}
        }}
        @keyframes pacerCoherent {{
            0%, 100% {{ transform: scale(0.85); background: #6C5CE7; box-shadow: 0 0 25px rgba(108, 92, 231, 0.35); }}
            50% {{ transform: scale(1.20); background: #00B894; box-shadow: 0 0 45px rgba(0, 184, 148, 0.65); }}
        }}
        .breath-orb-box {{ animation: pacerBox 16s infinite ease-in-out; }}
        .breath-orb-478 {{ animation: pacer478 19s infinite ease-in-out; }}
        .breath-orb-coherent {{ animation: pacerCoherent 11s infinite ease-in-out; }}
    </style>
    """
    st.markdown(clean_html(css), unsafe_allow_html=True)

def donut_chart(counts: dict, size=3.8):
    labels, values, colors = [], [], []
    total = sum(counts.values())
    for k, v in counts.items():
        if v > 0:
            labels.append(f"{k} ({v})")
            values.append(v)
            colors.append(style_for(k)["color"])
    if not values:
        return None
    fig, ax = plt.subplots(figsize=(size, size))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')
    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct='%1.0f%%',
        pctdistance=0.75,
        startangle=140,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2.5),
        textprops=dict(fontsize=9, fontweight='bold', color='#1E1E2F')
    )
    for at in autotexts:
        at.set_color('#ffffff')
        at.set_fontsize(9.0)
        at.set_fontweight('bold')
    
    ax.text(0, 0, f"{total}\nTotal", ha='center', va='center', fontsize=11, fontweight='800', color='#1E1E2F')
    ax.set(aspect="equal")
    plt.tight_layout()
    return fig

def render_dashboard_trend_chart(trend_data: dict):
    if not trend_data:
        return None
    dates = list(trend_data.keys())
    values = list(trend_data.values())
    if len(dates) == 0:
        return None

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#FAF9FE')

    formatted_dates = []
    for d_str in dates:
        try:
            dt = datetime.strptime(d_str[:10], "%Y-%m-%d")
            formatted_dates.append(dt.strftime("%b %d"))
        except Exception:
            formatted_dates.append(str(d_str)[-5:])

    ax.plot(formatted_dates, values, color='#6C5CE7', linewidth=2.8, marker='o', markersize=7, markerfacecolor='#ffffff', markeredgewidth=2.2, markeredgecolor='#6C5CE7', zorder=4)
    ax.fill_between(formatted_dates, values, 0, color='#6C5CE7', alpha=0.15, zorder=2)
    ax.axhline(0, color='#CBD5E1', linestyle='--', linewidth=1.2, zorder=1)

    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_yticklabels(['Distress', 'Low', 'Neutral', 'Happy', 'Amazing'], fontsize=9, fontweight='bold', color='#4A5568')
    ax.set_ylim(-2.4, 2.4)
    ax.tick_params(colors='#4A5568', labelsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#EAE6FA')
    ax.spines['bottom'].set_color('#EAE6FA')
    ax.grid(axis='y', linestyle=':', alpha=0.5, color='#CBD5E1', zorder=0)

    if len(formatted_dates) > 5:
        plt.xticks(rotation=28, ha='right')

    plt.tight_layout()
    return fig

def render_day_of_week_chart(history: list):
    if not history:
        return None
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    day_counts = {d: 0 for d in days}
    for h in history:
        d = h.get("mood_date")
        if d:
            if isinstance(d, str):
                try:
                    d = datetime.strptime(d[:10], "%Y-%m-%d").date()
                except Exception:
                    continue
            day_name = d.strftime("%a")
            if day_name in day_counts:
                day_counts[day_name] += 1

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#FAF9FE')

    max_v = max(day_counts.values()) if day_counts else 1
    bar_colors = ['#6C5CE7' if day_counts[d] == max_v and max_v > 0 else '#C7C2F8' for d in days]
    bars = ax.bar(days, [day_counts[d] for d in days], color=bar_colors, width=0.52, edgecolor='#E2E8F0', linewidth=1, zorder=3)
    ax.set_ylabel("Check-Ins", fontsize=9.5, fontweight='bold', color='#1E1E2F')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#EAE6FA')
    ax.spines['bottom'].set_color('#EAE6FA')
    ax.tick_params(colors='#1E1E2F', labelsize=9.5)
    ax.grid(axis='y', linestyle=':', alpha=0.5, color='#CBD5E1', zorder=0)

    ax.set_ylim(0, max(4, max_v + 1.5))
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.15, f"{int(h)}", ha='center', va='bottom', fontsize=9, fontweight='bold', color='#1E1E2F')

    plt.tight_layout()
    return fig

def render_colored_emotion_bar_chart(emotion_scores: dict):
    """Renders a beautiful multi-colored bar chart with distinct colors and clean labels for each emotion."""
    if not emotion_scores:
        return None

    color_map = {
        "Happy": "#00B894", "Surprise": "#0984E3", "Neutral": "#6C5CE7",
        "Sad": "#FD79A8", "Angry": "#D63031", "Fear": "#E17055",
        "Disgust": "#8395A7", "Stress": "#FF7675"
    }

    labels = []
    values = []
    colors = []
    for k, v in emotion_scores.items():
        name = k.capitalize()
        val = float(v)
        display_val = val * 100.0 if (val <= 1.0 and any(float(x) <= 1.0 for x in emotion_scores.values())) else val
        labels.append(name)
        values.append(display_val)
        colors.append(color_map.get(name, "#6C5CE7"))

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#FAF9FE')

    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor='#E2E8F0', linewidth=1.2, zorder=3)
    ax.set_ylabel("Confidence Score (%)" if max(values) > 1.5 else "Score", fontsize=10.5, fontweight='bold', color='#1E1E2F')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#EAE6FA')
    ax.spines['bottom'].set_color('#EAE6FA')
    ax.tick_params(colors='#1E1E2F', labelsize=9.5)
    ax.grid(axis='y', linestyle=':', alpha=0.5, color='#CBD5E1', zorder=0)

    max_v = max(values) if values else 1.0
    ax.set_ylim(0, max_v * 1.18 if max_v > 0 else 1.0)

    for bar in bars:
        h = bar.get_height()
        label_text = f"{h:.1f}%" if max_v > 1.5 else f"{h:.2f}"
        ax.text(bar.get_x() + bar.get_width()/2., h + (max_v * 0.02), label_text,
                ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#1E1E2F')

    plt.tight_layout()
    return fig

def enhance_facial_image(pil_img):
    """Enhances contrast and edge details to help the neural network distinguish subtle frowns, furrowed brows, and smile lines."""
    import cv2
    import numpy as np
    img_np = np.array(pil_img.convert("RGB"))
    try:
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    except Exception:
        return img_np

def calibrate_facial_emotions(raw_scores: dict, mode: str = "Balanced Dynamic (Recommended)"):
    """Calibrates raw FER emotion probabilities to eliminate standard dataset prior bias and capture subtle micro-expressions."""
    if "High Sensitivity" in mode:
        weights = {
            "neutral": 0.48, "happy": 0.80, "sad": 1.65,
            "angry": 1.60, "fear": 1.70, "surprise": 1.40, "disgust": 1.60
        }
    elif "Standard" in mode:
        weights = {k.lower(): 1.0 for k in raw_scores.keys()}
    else:  # Balanced Dynamic (Recommended)
        weights = {
            "neutral": 0.62, "happy": 0.85, "sad": 1.48,
            "angry": 1.42, "fear": 1.55, "surprise": 1.32, "disgust": 1.48
        }

    weighted = {}
    for emo, score in raw_scores.items():
        k = emo.lower()
        w = weights.get(k, 1.0)
        weighted[k] = max(0.0, float(score)) * w

    total = sum(weighted.values())
    if total > 0:
        normalized = {k.capitalize(): round((v / total) * 100.0, 1) for k, v in weighted.items()}
    else:
        normalized = {k.capitalize(): round(float(v), 1) for k, v in raw_scores.items()}

    dominant = max(normalized, key=normalized.get)
    sorted_emos = sorted(normalized.items(), key=lambda x: x[1], reverse=True)
    secondary = sorted_emos[1] if len(sorted_emos) > 1 else None

    return dominant, normalized, secondary

def render_facial_emotion_chart(emotion_scores: dict, chart_type: str, sort_order: str = "Descending (Highest to Lowest)"):
    """Renders facial emotion chart visualizations based on selected chart type and sort order."""
    import numpy as np

    scores_dict = {k.capitalize(): float(v) for k, v in emotion_scores.items()}
    emotion_emojis = {
        "Happy": "😄", "Surprise": "😲", "Neutral": "🙂",
        "Sad": "😟", "Angry": "😠", "Fear": "😨", "Disgust": "🤢"
    }
    color_map = {
        "Happy": "#00B894", "Surprise": "#0984E3", "Neutral": "#6C5CE7",
        "Sad": "#FD79A8", "Angry": "#D63031", "Fear": "#E17055", "Disgust": "#8395A7"
    }

    def sort_items(items, order):
        if "Descending" in order:
            return sorted(items, key=lambda x: x[1], reverse=True)
        elif "Ascending" in order:
            return sorted(items, key=lambda x: x[1], reverse=False)
        elif "Valence" in order:
            val_order = {"Happy": 1, "Surprise": 2, "Neutral": 3, "Sad": 4, "Fear": 5, "Angry": 6, "Disgust": 7}
            return sorted(items, key=lambda x: (val_order.get(x[0], 99), -x[1]))
        elif "Arousal" in order or "Intensity" in order:
            arousal_order = {"Angry": 1, "Fear": 2, "Surprise": 3, "Happy": 4, "Disgust": 5, "Sad": 6, "Neutral": 7}
            return sorted(items, key=lambda x: (arousal_order.get(x[0], 99), -x[1]))
        elif "Alphabetical" in order or "A to Z" in order:
            return sorted(items, key=lambda x: x[0])
        return sorted(items, key=lambda x: x[1], reverse=True)

    sorted_items = sort_items(list(scores_dict.items()), sort_order)
    raw_labels = [item[0] for item in sorted_items]
    labels_with_emoji = raw_labels
    values = [item[1] for item in sorted_items]
    colors = [color_map.get(lbl, "#6C5CE7") for lbl in raw_labels]
    clean_order_title = sort_order.split("(")[0].strip()

    if "Sorted Bar Chart" in chart_type or "Bar Chart" in chart_type:
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#FAF9FE')

        bars = ax.barh(labels_with_emoji, values, color=colors, height=0.55, edgecolor='#E2E8F0', linewidth=1)
        ax.set_xlabel("Confidence Percentage (%)", fontsize=11, fontweight='bold', color='#1E1E2F')
        ax.set_title(f"Facial Emotion Confidence Breakdown ({clean_order_title})", fontsize=13, fontweight='bold', color='#1E1E2F', pad=14)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#EAE6FA')
        ax.spines['bottom'].set_color('#EAE6FA')
        ax.tick_params(colors='#1E1E2F', labelsize=10.5)
        ax.set_xlim(0, max(100.0, max(values) + 14.0 if values else 100.0))
        ax.grid(axis='x', linestyle=':', alpha=0.5, color='#CBD5E1')

        for bar in bars:
            width = bar.get_width()
            ax.text(width + 1.2, bar.get_y() + bar.get_height()/2, f"{width:.1f}%",
                    va='center', ha='left', fontsize=10, fontweight='bold', color='#1E1E2F')

        plt.tight_layout()
        return fig

    elif "Donut Chart" in chart_type:
        filtered = [item for item in sorted_items if item[1] > 0.5]
        if not filtered:
            filtered = sorted_items
        d_raw_labels = [item[0] for item in filtered]
        d_labels = d_raw_labels
        d_values = [item[1] for item in filtered]
        d_colors = [color_map.get(lbl, "#6C5CE7") for lbl in d_raw_labels]

        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        fig.patch.set_facecolor('#ffffff')
        wedges, texts, autotexts = ax.pie(
            d_values, labels=d_labels, autopct='%1.1f%%', startangle=140, pctdistance=0.75,
            colors=d_colors, wedgeprops=dict(width=0.42, edgecolor='white', linewidth=2.5)
        )
        for t in texts:
            t.set_color('#1E1E2F')
            t.set_fontsize(10)
            t.set_fontweight('bold')
        for at in autotexts:
            at.set_color('#ffffff')
            at.set_fontsize(9.5)
            at.set_fontweight('bold')

        dom_emo = max(scores_dict, key=scores_dict.get)
        dom_score = scores_dict[dom_emo]
        ax.text(0, 0, f"{dom_emo}\n{dom_score:.1f}%",
                ha='center', va='center', fontsize=11, fontweight='bold', color='#1E1E2F')

        ax.set_title(f"Emotion Proportion Breakdown ({clean_order_title})", fontsize=13, fontweight='bold', color='#1E1E2F', pad=14)
        plt.tight_layout()
        return fig

    elif "Radar Chart" in chart_type:
        r_raw_labels = list(raw_labels)
        r_labels = r_raw_labels
        r_values = list(values)
        num_vars = len(r_labels)

        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        r_values += r_values[:1]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(5.8, 4.8), subplot_kw=dict(polar=True))
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#FAF9FE')

        ax.plot(angles, r_values, color='#6C5CE7', linewidth=2.5, linestyle='solid', marker='o', markersize=5)
        ax.fill(angles, r_values, color='#6C5CE7', alpha=0.25)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(r_labels, fontsize=10, fontweight='bold', color='#1E1E2F')
        ax.set_title(f"Facial Expression Polar Profile ({clean_order_title})", fontsize=13, fontweight='bold', color='#1E1E2F', pad=20)
        plt.tight_layout()
        return fig

    elif "Categorized Sentiment" in chart_type:
        pos = scores_dict.get("Happy", 0) + scores_dict.get("Surprise", 0)
        neu = scores_dict.get("Neutral", 0)
        neg = scores_dict.get("Sad", 0) + scores_dict.get("Angry", 0) + scores_dict.get("Fear", 0) + scores_dict.get("Disgust", 0)

        cat_dict = {"Positive\n(Happy, Surprise)": pos, "Neutral\n(Calm Focus)": neu, "Distress\n(Angry, Sad, Fear, Disgust)": neg}
        if "Ascending" in sort_order:
            cat_sorted = sorted(cat_dict.items(), key=lambda x: x[1])
        elif "Valence" in sort_order:
            cat_sorted = [("Positive\n(Happy, Surprise)", pos), ("Neutral\n(Calm Focus)", neu), ("Distress\n(Angry, Sad, Fear, Disgust)", neg)]
        else:
            cat_sorted = sorted(cat_dict.items(), key=lambda x: x[1], reverse=True)

        cat_labels = [item[0] for item in cat_sorted]
        cat_vals = [item[1] for item in cat_sorted]
        cat_colors = ["#00B894" if "Positive" in l else ("#6C5CE7" if "Neutral" in l else "#D63031") for l in cat_labels]

        fig, ax = plt.subplots(figsize=(7.0, 3.8))
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#FAF9FE')

        bars = ax.bar(cat_labels, cat_vals, color=cat_colors, width=0.45, edgecolor='#E2E8F0', linewidth=1)
        ax.set_ylabel("Cumulative Score (%)", fontsize=11, fontweight='bold', color='#1E1E2F')
        ax.set_title(f"Categorized Emotional Tone ({clean_order_title})", fontsize=13, fontweight='bold', color='#1E1E2F', pad=14)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#EAE6FA')
        ax.spines['bottom'].set_color('#EAE6FA')
        ax.set_ylim(0, max(100.0, max(cat_vals) + 12.0 if cat_vals else 100.0))
        ax.grid(axis='y', linestyle=':', alpha=0.5, color='#CBD5E1')

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1.2, f"{height:.1f}%",
                    ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#1E1E2F')

        plt.tight_layout()
        return fig

    elif "Micro-Expression Delta" in chart_type:
        baseline = 100.0 / max(1, len(scores_dict))
        delta_items = [(lbl, val - baseline) for lbl, val in zip(raw_labels, values)]

        d_labels = [item[0] for item in delta_items]
        d_vals = [item[1] for item in delta_items]
        d_colors = [
            "#00B894" if v > 0 and item[0] in ("Happy", "Surprise") else (
                "#D63031" if v > 0 and item[0] in ("Sad", "Angry", "Fear", "Disgust") else (
                    "#6C5CE7" if v > 0 else "#CBD5E1"
                )
            ) for item, v in zip(delta_items, d_vals)
        ]

        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        fig.patch.set_facecolor('#ffffff')
        ax.set_facecolor('#FAF9FE')

        bars = ax.barh(d_labels, d_vals, color=d_colors, height=0.55, edgecolor='#E2E8F0', linewidth=1)
        ax.axvline(0, color='#1E1E2F', linewidth=1.2, linestyle='--')
        ax.set_xlabel("Deviation from Uniform Baseline 14.3% (±Δ%)", fontsize=11, fontweight='bold', color='#1E1E2F')
        ax.set_title(f"Micro-Expression Delta ({clean_order_title})", fontsize=13, fontweight='bold', color='#1E1E2F', pad=14)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#EAE6FA')
        ax.spines['bottom'].set_color('#EAE6FA')
        ax.grid(axis='x', linestyle=':', alpha=0.5, color='#CBD5E1')

        for bar in bars:
            w = bar.get_width()
            offset = 1.0 if w >= 0 else -1.0
            ha_align = 'left' if w >= 0 else 'right'
            ax.text(w + offset, bar.get_y() + bar.get_height()/2, f"{w:+.1f}%",
                    va='center', ha=ha_align, fontsize=9.5, fontweight='bold', color='#1E1E2F')

        plt.tight_layout()
        return fig

    elif "Intensity & Valence Thermometer" in chart_type or "Thermometer" in chart_type:
        pos = scores_dict.get("Happy", 0) + scores_dict.get("Surprise", 0)
        neg = scores_dict.get("Sad", 0) + scores_dict.get("Angry", 0) + scores_dict.get("Fear", 0) + scores_dict.get("Disgust", 0)
        valence_score = pos - neg
        arousal_score = min(100.0, (scores_dict.get("Angry", 0) * 1.0 + scores_dict.get("Fear", 0) * 0.9 + scores_dict.get("Surprise", 0) * 0.85 + scores_dict.get("Happy", 0) * 0.75 + scores_dict.get("Disgust", 0) * 0.6))

        fig = plt.figure(figsize=(10.5, 4.2))
        fig.patch.set_facecolor('#ffffff')
        gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], height_ratios=[1, 1], hspace=0.45, wspace=0.35)

        # Left Panel: All 7 Facial Emotions
        ax_emo = fig.add_subplot(gs[:, 0])
        ax_emo.set_facecolor('#FAF9FE')
        bars = ax_emo.barh(labels_with_emoji, values, color=colors, height=0.55, edgecolor='#E2E8F0', linewidth=1)
        ax_emo.set_xlabel("Confidence (%)", fontsize=10.5, fontweight='bold', color='#1E1E2F')
        ax_emo.set_title(f"Face Emotion Breakdown ({clean_order_title})", fontsize=12, fontweight='bold', color='#1E1E2F', pad=10)
        ax_emo.spines['top'].set_visible(False)
        ax_emo.spines['right'].set_visible(False)
        ax_emo.spines['left'].set_color('#EAE6FA')
        ax_emo.spines['bottom'].set_color('#EAE6FA')
        ax_emo.set_xlim(0, max(100.0, max(values) + 14.0 if values else 100.0))
        ax_emo.grid(axis='x', linestyle=':', alpha=0.5, color='#CBD5E1')
        for bar in bars:
            w = bar.get_width()
            ax_emo.text(w + 1.0, bar.get_y() + bar.get_height()/2, f"{w:.1f}%",
                        va='center', ha='left', fontsize=9.5, fontweight='bold', color='#1E1E2F')

        # Right Panel Top: Valence Index
        ax_val = fig.add_subplot(gs[0, 1])
        ax_val.set_facecolor('#FAF9FE')
        val_color = "#00B894" if valence_score >= 0 else "#D63031"
        ax_val.barh(["Valence"], [valence_score], color=val_color, height=0.45, edgecolor='#E2E8F0', linewidth=1)
        ax_val.set_xlim(-100, 100)
        ax_val.axvline(0, color='#1E1E2F', linestyle='--', linewidth=1)
        val_status = "Positive Tone" if valence_score >= 0 else "Distress / Tension"
        ax_val.set_title(f"Emotional Valence: {valence_score:+.1f} ({val_status})", fontsize=11, fontweight='bold', color='#1E1E2F', pad=8)
        ax_val.spines['top'].set_visible(False); ax_val.spines['right'].set_visible(False)
        ax_val.spines['left'].set_color('#EAE6FA'); ax_val.spines['bottom'].set_color('#EAE6FA')
        ax_val.grid(axis='x', linestyle=':', alpha=0.5, color='#CBD5E1')

        # Right Panel Bottom: Arousal / Tension Meter
        ax_arousal = fig.add_subplot(gs[1, 1])
        ax_arousal.set_facecolor('#FAF9FE')
        arousal_color = "#6C5CE7" if arousal_score < 35 else ("#E17055" if arousal_score < 70 else "#D63031")
        ax_arousal.barh(["Arousal"], [arousal_score], color=arousal_color, height=0.45, edgecolor='#E2E8F0', linewidth=1)
        ax_arousal.set_xlim(0, 100)
        arousal_status = "Calm" if arousal_score < 35 else ("Active" if arousal_score < 70 else "High Tension")
        ax_arousal.set_title(f"Activation / Tension: {arousal_score:.1f}% ({arousal_status})", fontsize=11, fontweight='bold', color='#1E1E2F', pad=8)
        ax_arousal.spines['top'].set_visible(False); ax_arousal.spines['right'].set_visible(False)
        ax_arousal.spines['left'].set_color('#EAE6FA'); ax_arousal.spines['bottom'].set_color('#EAE6FA')
        ax_arousal.grid(axis='x', linestyle=':', alpha=0.5, color='#CBD5E1')

        plt.tight_layout()
        return fig

    return None


def show_pyplot(fig):
    """Safely renders a matplotlib figure and frees memory immediately to prevent Streamlit Cloud OOM."""
    if fig is not None:
        try:
            st.pyplot(fig, clear_figure=True)
        finally:
            try:
                plt.close(fig)
            except Exception:
                pass

def metric_tile(label, value, sub=None):
    sub_html = f"<div class='mm-sub'>{sub}</div>" if sub else ""
    html = f"<div class='mm-metric'><div class='mm-label'>{label}</div><div class='mm-value'>{value}</div>{sub_html}</div>"
    st.markdown(clean_html(html), unsafe_allow_html=True)

inject_css()

@st.cache_resource
def setup():
    try:
        init_db()
    except Exception as e:
        print(f"[DB Warning] Could not connect to remote database: {e}")

setup()

if "page" not in st.session_state: st.session_state.page = "welcome"
if "auth_mode" not in st.session_state: st.session_state.auth_mode = "login"
if "token" not in st.session_state: st.session_state.token = None
if "email" not in st.session_state: st.session_state.email = None
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "cal_year" not in st.session_state: st.session_state.cal_year = date.today().year
if "cal_month" not in st.session_state: st.session_state.cal_month = date.today().month
if "today_mood_saved" not in st.session_state: st.session_state.today_mood_saved = False
if "nav" not in st.session_state: st.session_state.nav = "Home"
if "q_form_reset" not in st.session_state: st.session_state.q_form_reset = 0
if "face_analysis_result" not in st.session_state: st.session_state.face_analysis_result = None
if "last_face_image" not in st.session_state: st.session_state.last_face_image = None
if "picked_mood" not in st.session_state: st.session_state.picked_mood = None
if "face_chart_type" not in st.session_state: st.session_state.face_chart_type = "📊 Sorted Bar Chart (Score)"
if "face_sort_order" not in st.session_state: st.session_state.face_sort_order = "Descending (Highest to Lowest)"

def goto_auth(mode):
    st.session_state.auth_mode = mode
    st.session_state.page = "auth"
    st.rerun()

def valid_pw(pw):
    return len(pw) >= 8 and re.search(r"[A-Za-z]", pw) and re.search(r"[0-9]", pw)

# ================= AUTHENTICATED APP SECTION =================
if st.session_state.token and st.session_state.page != "welcome":
    user = read_token(st.session_state.token)
    if not user:
        # Token expired or invalid
        st.session_state.token = None
        st.session_state.page = "auth"
        st.session_state.auth_mode = "login"
        st.rerun()

    role = user.get("role", "employee")
    headers = {"Authorization": f"Bearer {st.session_state.token}"}

    with st.sidebar:
        st.markdown(
            clean_html(f"""
            <div style='display:flex;align-items:center;gap:10px;padding:12px 4px 16px 4px;'>
                <span style='font-size:28px'>🧠</span>
                <span style='font-size:22px;font-weight:800;color:{TEXT_MAIN}'>Mood<span style='color:{PRIMARY_PURPLE}'>Mentor</span></span>
            </div>
            """), unsafe_allow_html=True,
        )

        if st.button("🌐 Visit Website / Home", use_container_width=True):
            st.session_state.page = "welcome"
            st.rerun()

        st.divider()

        if role == "employee":
            nav_options = ["Home", "Journal", "Questionnaire", "Wellness Chat", "Face Emotion AI", "Dashboard"]
        else:
            nav_options = ["Reports", "Dashboard"]

        st.session_state.nav = st.radio(
            "Navigate", nav_options,
            index=nav_options.index(st.session_state.nav) if st.session_state.nav in nav_options else 0,
            label_visibility="collapsed",
        )
        st.divider()
        st.caption(f"Signed in as **{user['username']}**")
        st.caption(f"{user['email']} · {role.capitalize()}")
        if st.button("Log out", use_container_width=True):
            st.session_state.token = None
            st.session_state.page = "welcome"
            st.rerun()

    greeting = "Good Morning" if datetime.now().hour < 12 else (
        "Good Afternoon" if datetime.now().hour < 18 else "Good Evening")
    st.markdown(
        clean_html(f"""
        <div class='mm-header'>
            <div>
                <h2>{greeting}, {user['username']}! 👋</h2>
                <p>Here's your real-time emotional wellness overview.</p>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    if role == "employee":
        section = st.session_state.nav

        if section == "Home":
            history_all = get_user_mood_history(user["id"], limit=500)
            latest = history_all[0] if history_all else None
            today_count = sum(1 for h in history_all if h["mood_date"] == date.today())
            
            streak = 0
            day_set = {h["mood_date"] for h in history_all}
            day_ptr = date.today()
            if day_ptr not in day_set:
                day_ptr = date.fromordinal(day_ptr.toordinal() - 1)
            while day_ptr in day_set:
                streak += 1
                day_ptr = date.fromordinal(day_ptr.toordinal() - 1)

            positive_count = sum(1 for h in history_all if h["sentiment"] in ("Amazing", "Happy", "Very Happy"))
            overall_score = int(100 * positive_count / len(history_all)) if history_all else 0

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                if latest:
                    s = style_for(latest["sentiment"])
                    metric_tile("Current Mood", f"{s['emoji']} {latest['sentiment']}")
                else:
                    metric_tile("Current Mood", "—")
            with m2:
                metric_tile("Overall Score", f"{overall_score}%", "Positive" if overall_score >= 50 else "Needs care")
            with m3:
                metric_tile("Entries Today", today_count)
            with m4:
                metric_tile("Current Streak", f"{streak} Days")

            st.write("")

            # ---- Interactive Mood Check-in Card ----
            st.markdown('<div class="mm-card">', unsafe_allow_html=True)
            st.subheader("How Do You Feel Right Now?")
            now = datetime.now()
            st.caption(f"📅 {now.strftime('%A, %B %d, %Y')}  ·  🕒 {now.strftime('%H:%M')}")
            st.write("")

            cols = st.columns(len(MOOD_LABELS))
            picked = st.session_state.get("picked_mood")
            for col, label in zip(cols, MOOD_LABELS):
                s = style_for(label)
                is_selected = picked == label
                border_css = f"border: 2px solid {PRIMARY_PURPLE}; background:{ACCENT_PURPLE_LIGHT};" if is_selected else "border: 1px solid #EAE6FA;"
                with col:
                    st.markdown(
                        clean_html(f"""
                        <div style='text-align:center;padding:16px;border-radius:16px;{border_css}'>
                            <div style='font-size:40px'>{s['emoji']}</div>
                            <div style='color:{s['color']};font-weight:700;margin-top:6px;'>{label}</div>
                        </div>
                        """),
                        unsafe_allow_html=True,
                    )
                    st.write("")
                    if st.button("Select", key=f"pick_{label}", use_container_width=True):
                        st.session_state.picked_mood = label
                        st.rerun()

            st.write("")
            confirm_col = st.columns([2, 1, 2])[1]
            with confirm_col:
                disabled = picked is None
                if st.button("Save Daily Mood", type="primary", disabled=disabled, use_container_width=True):
                    save_manual_mood(user["id"], st.session_state.picked_mood)
                    st.session_state.today_mood_saved = True
                    st.session_state.picked_mood = None
                    st.rerun()

            if st.session_state.today_mood_saved:
                st.success("Today's mood saved successfully!")
                st.session_state.today_mood_saved = False
            st.markdown("</div>", unsafe_allow_html=True)

            # ---- Calendar View ----
            st.markdown('<div class="mm-card">', unsafe_allow_html=True)
            st.subheader("Your Mood Calendar")

            nav_l, nav_mid, nav_r = st.columns([1, 3, 1])
            if nav_l.button("← Prev"):
                m, y = st.session_state.cal_month - 1, st.session_state.cal_year
                if m == 0: m, y = 12, y - 1
                st.session_state.cal_month, st.session_state.cal_year = m, y
                st.rerun()
            if nav_r.button("Next →"):
                m, y = st.session_state.cal_month + 1, st.session_state.cal_year
                if m == 13: m, y = 1, y + 1
                st.session_state.cal_month, st.session_state.cal_year = m, y
                st.rerun()
            nav_mid.markdown(
                f"<h4 style='text-align:center;margin:0;'>{calendar.month_name[st.session_state.cal_month]} "
                f"{st.session_state.cal_year}</h4>", unsafe_allow_html=True,
            )
            st.write("")

            logs = get_mood_logs_for_month(user["id"], st.session_state.cal_year, st.session_state.cal_month)
            by_day = {row["mood_date"].day: row for row in logs}

            weeks = calendar.Calendar(firstweekday=6).monthdayscalendar(
                st.session_state.cal_year, st.session_state.cal_month
            )
            day_names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
            header_cols = st.columns(7)
            for c, name in zip(header_cols, day_names):
                c.markdown(f"<p style='text-align:center;font-weight:700;color:{TEXT_MUTED}'>{name}</p>", unsafe_allow_html=True)

            for week in weeks:
                cols = st.columns(7)
                for col, day_num in zip(cols, week):
                    if day_num == 0:
                        col.write("")
                        continue
                    entry = by_day.get(day_num)
                    s = style_for(entry["sentiment"] if entry else None)
                    time_label = entry["created_at"].strftime("%H:%M") if (entry and entry.get("created_at")) else ""
                    col.markdown(
                        clean_html(f"""
                        <div title='{time_label}' style='text-align:center;padding:10px 4px;border-radius:12px;background:{s['color']}15;border:1px solid {s['color']}40;margin-bottom:8px;'>
                            <div style='font-size:11px;font-weight:700;color:{TEXT_MUTED}'>{day_num}</div>
                            <div style='font-size:22px;margin:2px 0;'>{s['emoji']}</div>
                            <div style='font-size:9px;color:{TEXT_MUTED}'>{time_label}</div>
                        </div>
                        """),
                        unsafe_allow_html=True,
                    )

            legend = " · ".join(f"{style_for(l)['emoji']} {l}" for l in MOOD_LABELS)
            st.caption(f"{legend} · Hover over days to view timestamps")
            st.markdown("</div>", unsafe_allow_html=True)

        elif section == "Journal":
            st.markdown('<div class="mm-card">', unsafe_allow_html=True)
            st.subheader("📓 AI Journal")

            journal_tab, batch_tab, history_tab = st.tabs(["✍️ Write Journal Entry", "📁 Batch File Analysis", "📜 Past Entries"])

            with journal_tab:
                journal_text = st.text_area("Journal Entry", height=150, placeholder="Write about how your day went...", label_visibility="collapsed")
                if st.button("Analyze Journal Entry", type="primary"):
                    if not journal_text.strip():
                        st.warning("Write something first.")
                    else:
                        with st.spinner("Analyzing entry…"):
                            try:
                                r = process_employee_feedback(journal_text)
                                save_mood_log(user["id"], r["final_sentiment"], r["final_emotion"], r["sentiment_scores"]["compound"], journal_text, confidence=r.get("emotion_confidence"))
                                st.success(f"Saved! Sentiment: **{r['final_sentiment']}**, Emotion: **{r['final_emotion']}**")

                                st.info(f"**Detected Language:** {r.get('detected_language', 'English')} ({r.get('language_code', 'en')})")

                                t1, t2 = st.tabs(["Metrics & Sentiment", "Detailed Pipeline Breakdown"])
                                with t1:
                                    scores = r["sentiment_scores"]
                                    st.progress(max(0.0, min(1.0, (scores['compound'] + 1) / 2)), text=f"Compound Score: {scores['compound']:.3f}")
                                    fig_emo = render_colored_emotion_bar_chart(r["emotion_scores"])
                                    if fig_emo:
                                        show_pyplot(fig_emo)
                                    else:
                                        st.bar_chart(r["emotion_scores"])
                                    if r.get("emoji_list"):
                                        st.write("**Emoji Processing (Extracted Emojis):**", " ".join(r["emoji_list"]))
                                with t2:
                                    with st.expander("🧹 Text Cleaning and Normalisation"):
                                        st.write(r.get("cleaned_text", ""))
                                    with st.expander("✂️ Sentence Segmentation"):
                                        for idx, sent in enumerate(r.get("sentences", []), 1):
                                            st.markdown(f"**{idx}.** {sent}")
                                    with st.expander("🧩 Tokenization"):
                                        st.write("**Original Tokens:**", r.get("original_tokens", []))
                                        st.write("**Filtered Tokens:**", r.get("filtered_tokens", []))
                                    with st.expander("🌐 Translation to English"):
                                        st.write(r.get("translated_text", ""))
                                    with st.expander("🌱 Lemmatization"):
                                        st.write(r.get("lemmatized_text", ""))
                                    with st.expander("📊 Preprocessing Statistics Generation"):
                                        m1, m2, m3 = st.columns(3)
                                        m1.metric("Characters", len(journal_text))
                                        m2.metric("Sentences", len(r.get("sentences", [])))
                                        m3.metric("Emojis Found", len(r.get("emoji_list", [])))
                            except Exception as e:
                                st.error(f"Error processing journal entry: {e}")

            with batch_tab:
                uploaded = st.file_uploader("Upload CSV or TXT file", type=["csv", "txt"])
                column_name = None
                if uploaded is not None:
                    is_csv = uploaded.name.lower().endswith(".csv")
                    if is_csv:
                        column_name = st.text_input("Feedback column name (leave blank to use the last column)", placeholder="e.g. employee_comments").strip() or None

                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("👀 Upload & Preview", use_container_width=True):
                            try:
                                content = uploaded.getvalue()
                                if is_csv:
                                    df_preview = pd.read_csv(io.BytesIO(content))
                                    cols = list(df_preview.columns)
                                    st.success(f"**Rows detected:** {len(df_preview)}")
                                    st.markdown(f"**Columns:** `{', '.join(cols)}`")
                                    st.dataframe(df_preview.head(5), use_container_width=True)
                                else:
                                    lines = content.decode("utf-8", errors="ignore").splitlines()
                                    st.success(f"**Lines detected:** {len(lines)}")
                                    st.text("\n".join(lines[:10]))
                            except Exception as e:
                                st.error(f"Error previewing file: {e}")

                    with c2:
                        if st.button("🚀 Run Batch NLP Analysis", use_container_width=True, type="primary"):
                            with st.spinner("Processing file through NLP pipeline..."):
                                try:
                                    content = uploaded.getvalue()
                                    if is_csv:
                                        df = pd.read_csv(io.BytesIO(content))
                                        col = column_name if (column_name and column_name in df.columns) else df.columns[-1]
                                        text_data = " ".join(df[col].dropna().astype(str).tolist())
                                    else:
                                        text_data = content.decode("utf-8", errors="ignore")

                                    r = process_employee_feedback(text_data)
                                    save_mood_log(user["id"], r["final_sentiment"], r["final_emotion"], r["sentiment_scores"]["compound"], text_data[:500], confidence=r.get("emotion_confidence"))
                                    st.success(f"Batch Analysis Complete! Primary Emotion: **{r['final_emotion']}**")
                                    st.info(f"**Detected Language:** {r.get('detected_language', 'English')} ({r.get('language_code', 'en')})")

                                    t1, t2 = st.tabs(["Metrics & Sentiment", "Detailed Pipeline Breakdown"])
                                    with t1:
                                        scores = r["sentiment_scores"]
                                        st.progress(max(0.0, min(1.0, (scores['compound'] + 1) / 2)), text=f"Compound Score: {scores['compound']:.3f}")
                                        fig_emo = render_colored_emotion_bar_chart(r["emotion_scores"])
                                        if fig_emo:
                                            show_pyplot(fig_emo)
                                        else:
                                            st.bar_chart(r["emotion_scores"])
                                        if r.get("emoji_list"):
                                            st.write("**Emoji Processing (Extracted Emojis):**", " ".join(r["emoji_list"]))
                                    with t2:
                                        with st.expander("🧹 Text Cleaning and Normalisation"):
                                            st.write(r.get("cleaned_text", ""))
                                        with st.expander("✂️ Sentence Segmentation"):
                                            for idx, sent in enumerate(r.get("sentences", []), 1):
                                                st.markdown(f"**{idx}.** {sent}")
                                        with st.expander("🧩 Tokenization"):
                                            st.write("**Original Tokens:**", r.get("original_tokens", []))
                                            st.write("**Filtered Tokens:**", r.get("filtered_tokens", []))
                                        with st.expander("🌐 Translation to English"):
                                            st.write(r.get("translated_text", ""))
                                        with st.expander("🌱 Lemmatization"):
                                            st.write(r.get("lemmatized_text", ""))
                                        with st.expander("📊 Preprocessing Statistics Generation"):
                                            m1, m2, m3 = st.columns(3)
                                            m1.metric("Characters", len(text_data))
                                            m2.metric("Sentences", len(r.get("sentences", [])))
                                            m3.metric("Emojis Found", len(r.get("emoji_list", [])))
                                except Exception as e:
                                    st.error(f"Error running NLP analysis: {e}")

            with history_tab:
                history = [h for h in get_user_mood_history(user["id"], limit=20) if h["journal_text"]]
                if not history:
                    st.caption("No past journal entries logged.")
                for h in history:
                    s = style_for(h["sentiment"])
                    time_str = h["created_at"].strftime("%Y-%m-%d %H:%M") if h.get("created_at") else str(h.get("mood_date", ""))
                    with st.expander(f"{s['emoji']} {h['sentiment']} — {time_str}"):
                        st.write(h["journal_text"])

            st.markdown("</div>", unsafe_allow_html=True)

        elif section == "Questionnaire":
            st.markdown('<div class="mm-card">', unsafe_allow_html=True)
            st.subheader("Wellness Check-in")
            st.caption("A quick 12-question check-in. Your ratings feed a short wellness score; the rest just helps tailor the suggestion you get afterward.")
            st.write("")

            form_key = f"wellness_questionnaire_{st.session_state.q_form_reset}"

            with st.form(form_key):
                q1 = st.radio("How are you feeling right now?", ["Very Happy", "Happy", "Neutral", "Sad", "Angry", "Anxious/Fearful"], index=None, key=f"q1_{st.session_state.q_form_reset}")
                q2 = st.radio("How would you rate your overall mood today?", ["1 - Very Poor", "2 - Poor", "3 - Average", "4 - Good", "5 - Excellent"], index=None, key=f"q2_{st.session_state.q_form_reset}")
                q3 = st.radio("How stressed do you feel right now?", ["Not stressed", "Slightly stressed", "Moderately stressed", "Highly stressed", "Extremely stressed"], index=None, key=f"q3_{st.session_state.q_form_reset}")
                q4 = st.radio("What is the main thing affecting your mood today?", ["Work", "Relationships", "Financial concerns", "Health", "Family", "Sleep/Fatigue", "Personal concerns", "Nothing specific", "Other"], index=None, key=f"q4_{st.session_state.q_form_reset}")
                q5 = st.radio("How would you describe your energy level today?", ["Very Low", "Low", "Moderate", "High", "Very High"], index=None, key=f"q5_{st.session_state.q_form_reset}")
                q6 = st.radio("How well did you sleep recently?", ["Very Poor", "Poor", "Average", "Good", "Excellent"], index=None, key=f"q6_{st.session_state.q_form_reset}")
                q7 = st.radio("How often have you been experiencing negative emotions recently?", ["Never", "Rarely", "Sometimes", "Often", "Very Often"], index=None, key=f"q7_{st.session_state.q_form_reset}")
                q8 = st.radio("How confident are you in managing your emotions today?", ["Not confident", "Slightly confident", "Moderately confident", "Very confident", "Extremely confident"], index=None, key=f"q8_{st.session_state.q_form_reset}")
                q9 = st.radio("What would help you feel better right now?", ["Relaxation", "Someone to talk to", "Motivation", "Taking a break", "Organizing my tasks", "Physical activity", "Sleep/rest", "I'm not sure"], index=None, key=f"q9_{st.session_state.q_form_reset}")
                q10 = st.radio("What kind of support would you prefer right now?", ["Breathing/Relaxation Exercise", "Journaling Prompt", "Motivational Content", "Cognitive Reframing", "Mindfulness Activity", "Professional Support Information"], index=None, key=f"q10_{st.session_state.q_form_reset}")
                q11 = st.radio("Would you like to talk about what is bothering you?", ["Yes", "Maybe", "No"], index=None, key=f"q11_{st.session_state.q_form_reset}")
                q12 = st.radio("Would you like MoodMentor to personalize future recommendations based on your answers?", ["Yes", "No"], index=None, key=f"q12_{st.session_state.q_form_reset}")

                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    submitted = st.form_submit_button("Submit check-in", type="primary", use_container_width=True)
                with btn_col2:
                    cleared = st.form_submit_button("Clear", use_container_width=True)

                if submitted:
                    if q1:
                        save_manual_mood(user["id"], q1)
                        st.success("Check-in submitted and saved successfully!")
                    else:
                        st.warning("Please answer at least the first question.")

                if cleared:
                    st.session_state.q_form_reset += 1
                    st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="mm-card">', unsafe_allow_html=True)
            st.subheader("Past check-ins")

            past_logs = get_user_mood_history(user["id"], limit=10)
            if past_logs:
                table_data = []
                for log in past_logs:
                    table_data.append({
                        "Date": log["created_at"].strftime("%Y-%m-%d %H:%M") if log.get("created_at") else str(log.get("mood_date", "")),
                        "Mood": log.get("sentiment", "Normal"),
                        "Emotion": log.get("emotion") or "—",
                        "Source": log.get("source", "manual").capitalize()
                    })

                df_export = pd.DataFrame(table_data)
                st.dataframe(df_export, use_container_width=True)

                csv_data = df_export.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Export CSV",
                    data=csv_data,
                    file_name="past_check_ins.csv",
                    mime="text/csv",
                )
            else:
                st.caption("No past check-ins available yet.")

            st.markdown("</div>", unsafe_allow_html=True)

        elif section == "Wellness Chat":
            # Initialize session state for Wellness Chat
            if "coaching_track" not in st.session_state:
                st.session_state.coaching_track = "🌟 General Wellness"
            if "chat_followups" not in st.session_state:
                st.session_state.chat_followups = []
            if "pinned_advice" not in st.session_state:
                st.session_state.pinned_advice = []
            if "worry_reframe_result" not in st.session_state:
                st.session_state.worry_reframe_result = None

            current_track_key = st.session_state.coaching_track
            track_info = COACHING_TRACKS.get(current_track_key, COACHING_TRACKS["🌟 General Wellness"])

            # Auto-respond if the last turn in chat_history is a user prompt without an assistant reply
            if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
                last_msg = st.session_state.chat_history[-1]["content"]
                recent_history = st.session_state.chat_history[-10:-1]
                try:
                    with st.spinner(f"✨ MoodMentor AI ({track_info['badge']}) is reflecting..."):
                        chat_res = wellness_chat_reply(last_msg, history=recent_history, coaching_track=track_info["tag"])
                        reply = chat_res.get("reply", "I'm here to support your wellness — tell me more about what you're experiencing.")
                        st.session_state.chat_followups = chat_res.get("suggestions", [])
                except Exception:
                    reply = "I'm here and listening! How can I support your well-being right now?"
                    st.session_state.chat_followups = get_wellness_chat_followups(last_msg, reply, track=track_info["tag"])
                st.session_state.chat_history.append({"role": "assistant", "content": reply})
                st.rerun()

            st.markdown('<div class="mm-card">', unsafe_allow_html=True)

            # --- ChatGPT Header Bar ---
            col_h_left, col_h_right = st.columns([2.2, 1.4])
            with col_h_left:
                st.markdown(
                    clean_html(f"""
                    <div style='display:flex; align-items:center; gap:12px;'>
                        <div style='width:46px; height:46px; background:linear-gradient(135deg, {PRIMARY_PURPLE}, #0984E3); border-radius:14px; display:flex; align-items:center; justify-content:center; font-size:24px; color:#ffffff; box-shadow:0 6px 18px rgba(108,92,231,0.3);'>
                            ✨
                        </div>
                        <div>
                            <div style='font-size:21px; font-weight:800; color:{TEXT_MAIN}; display:flex; align-items:center; gap:8px;'>
                                MoodMentor GPT
                                <span style='font-size:11.5px; background:{ACCENT_PURPLE_LIGHT}; color:{PRIMARY_PURPLE}; padding:2px 10px; border-radius:12px; font-weight:700; border:1px solid #D6C7FF;'>{track_info['badge']}</span>
                            </div>
                            <div style='font-size:12.5px; color:{TEXT_MUTED}; margin-top:2px;'>
                                {track_info['description']}
                            </div>
                        </div>
                    </div>
                    """),
                    unsafe_allow_html=True
                )
            with col_h_right:
                c_clr_btn, c_exp_btn, c_stat = st.columns([1.1, 1.1, 0.9])
                with c_clr_btn:
                    if st.session_state.chat_history:
                        if st.button("🗑️ New Chat", use_container_width=True, help="Clear conversation and start fresh"):
                            st.session_state.chat_history = []
                            st.session_state.chat_followups = []
                            st.rerun()
                with c_exp_btn:
                    if st.session_state.chat_history:
                        # Build formatted transcript
                        transcript_lines = [f"# MoodMentor AI Wellness Chat Transcript", f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", f"Focus Track: {current_track_key}\n---"]
                        for turn in st.session_state.chat_history:
                            speaker = "👤 You" if turn["role"] == "user" else "🧠 MoodMentor AI"
                            transcript_lines.append(f"\n### {speaker}\n{turn['content']}")
                        transcript_text = "\n".join(transcript_lines)
                        st.download_button(
                            label="📥 Export",
                            data=transcript_text,
                            file_name=f"wellness_chat_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
                            mime="text/markdown",
                            use_container_width=True,
                            help="Download complete chat session as Markdown"
                        )
                with c_stat:
                    if hasattr(st, "popover"):
                        with st.popover("🆘 Crisis Help", use_container_width=True):
                            st.markdown("### 24/7 Confidential Crisis Support")
                            st.markdown(
                                "If you or someone you know is in acute distress:\n\n"
                                "• **India (AASRA):** 📞 `+91-9820466726` (24/7 Free)\n"
                                "• **India (Vandrevala Foundation):** 📞 `+91-9999666555`\n"
                                "• **US / Canada (Crisis Lifeline):** 📞 `988` (Call or Text)\n"
                                "• **UK (Samaritans):** 📞 `116 123`\n"
                                "• **Corporate EAP:** Contact your company HR for confidential employee counseling."
                            )
                    else:
                        with st.expander("🆘 Crisis Help"):
                            st.markdown("### 24/7 Confidential Crisis Support")
                            st.markdown(
                                "If you or someone you know is in acute distress:\n\n"
                                "• **India (AASRA):** 📞 `+91-9820466726` (24/7 Free)\n"
                                "• **India (Vandrevala Foundation):** 📞 `+91-9999666555`\n"
                                "• **US / Canada (Crisis Lifeline):** 📞 `988` (Call or Text)\n"
                                "• **UK (Samaritans):** 📞 `116 123`\n"
                                "• **Corporate EAP:** Contact your company HR for confidential employee counseling."
                            )

            # --- Coaching Track Selector Tabs ---
            st.markdown("<div style='margin-top:14px; margin-bottom:6px; font-size:12.5px; font-weight:700; color:#4A5568;'>🎯 Select Focus Track:</div>", unsafe_allow_html=True)
            track_options = list(COACHING_TRACKS.keys())
            default_val = st.session_state.coaching_track if st.session_state.coaching_track in track_options else track_options[0]
            if hasattr(st, "segmented_control"):
                selected_track = st.segmented_control(
                    "Coaching Track",
                    track_options,
                    default=default_val,
                    label_visibility="collapsed"
                )
            else:
                default_idx = track_options.index(default_val) if default_val in track_options else 0
                selected_track = st.radio(
                    "Coaching Track",
                    track_options,
                    index=default_idx,
                    horizontal=True,
                    label_visibility="collapsed"
                )
            if selected_track and selected_track != st.session_state.coaching_track:
                st.session_state.coaching_track = selected_track
                st.rerun()

            # --- Interactive In-Chat Wellness Toolkit Expander ---
            with st.expander("🛠️ Interactive Wellness Toolkit (Live Breath Pacer, Worry Reframer & Mood Pulse)", expanded=False):
                tool_tab1, tool_tab2, tool_tab3 = st.tabs(["🌬️ Visual Breath Pacer", "📝 1-Min Worry-To-Action Reframer", "🎯 Session Mood & Energy Pulse"])
                
                with tool_tab1:
                    bp_c1, bp_c2 = st.columns([1.2, 1.8])
                    with bp_c1:
                        pacer_mode = st.radio(
                            "Breathing Technique:",
                            ["Box Breathing (4-4-4-4)", "4-7-8 Deep Calm", "Coherent Calm (5.5s In, 5.5s Out)"],
                            key="pacer_mode_select"
                        )
                        if "Box" in pacer_mode:
                            st.caption("🔷 **Box Breathing:** 4s Inhale ➔ 4s Hold ➔ 4s Exhale ➔ 4s Hold. Best for acute stress and grounding.")
                        elif "4-7-8" in pacer_mode:
                            st.caption("🌙 **4-7-8 Rhythm:** 4s Inhale ➔ 7s Hold ➔ 8s Exhale. Best for evening wind-down and lowering heart rate.")
                        else:
                            st.caption("🌊 **Coherent Rhythm:** 5.5s Inhale ➔ 5.5s Exhale. Best for heart-rate variability and calm focus.")

                    with bp_c2:
                        orb_class = "breath-orb-box" if "Box" in pacer_mode else ("breath-orb-478" if "4-7-8" in pacer_mode else "breath-orb-coherent")
                        pacer_guide = "4s Inhale ➔ 4s Hold ➔ 4s Exhale ➔ 4s Hold" if "Box" in pacer_mode else ("4s Inhale ➔ 7s Hold ➔ 8s Exhale" if "4-7-8" in pacer_mode else "5.5s Inhale ➔ 5.5s Exhale")
                        st.markdown(
                            clean_html(f"""
                            <div style='text-align:center; padding:16px; background:#FAF9FE; border-radius:16px; border:1px solid #EAE6FA;'>
                                <div style='display:flex; justify-content:center; align-items:center; height:120px;'>
                                    <div class='{orb_class}' style='width:70px; height:70px; border-radius:50%; display:flex; align-items:center; justify-content:center; color:white; font-size:20px; font-weight:800;'>
                                        🌬️
                                    </div>
                                </div>
                                <div style='font-size:13px; font-weight:700; color:{PRIMARY_PURPLE}; margin-top:8px;'>
                                    {pacer_guide}
                                </div>
                                <div style='font-size:11px; color:{TEXT_MUTED}; margin-top:2px;'>
                                    Follow the pulsing orb: Inhale as it expands, hold when steady, exhale as it contracts.
                                </div>
                            </div>
                            """),
                            unsafe_allow_html=True
                        )

                with tool_tab2:
                    st.markdown("**Separate uncontrollable worries into actionable micro-steps:**")
                    worry_in = st.text_input("What situation or thought is currently stressing you?", placeholder="e.g., I have 3 tight deadlines and I'm worried my presentation will fail tomorrow", key="worry_text_field")
                    if st.button("🔄 Triage & Reframe Worry", key="btn_reframe_worry"):
                        if worry_in.strip():
                            st.session_state.worry_reframe_result = worry_in.strip()
                        else:
                            st.warning("Please enter a situation to reframe.")

                    if st.session_state.worry_reframe_result:
                        w_res = st.session_state.worry_reframe_result
                        rw_c1, rw_c2 = st.columns(2)
                        with rw_c1:
                            st.markdown(
                                clean_html(f"""
                                <div style='background:#EBFEEB; border:1px solid #00B894; border-radius:12px; padding:12px 14px;'>
                                    <div style='font-size:13px; font-weight:800; color:#007955;'>✅ 100% In Your Control (Action Step)</div>
                                    <div style='font-size:12px; color:#1E1E2F; margin-top:6px; line-height:1.4;'>
                                        • Dedicate 10 minutes to write 3 anchor bullet points.<br/>
                                        • Practice the 2-minute physiological sigh before starting.<br/>
                                        • Communicate workload boundaries respectfully.
                                    </div>
                                </div>
                                """),
                                unsafe_allow_html=True
                            )
                        with rw_c2:
                            st.markdown(
                                clean_html(f"""
                                <div style='background:#F0F4FF; border:1px solid #0984E3; border-radius:12px; padding:12px 14px;'>
                                    <div style='font-size:13px; font-weight:800; color:#0652DD;'>🍃 Outside Your Control (Consciously Release)</div>
                                    <div style='font-size:12px; color:#1E1E2F; margin-top:6px; line-height:1.4;'>
                                        • Other people's emotional reactions or scrutiny.<br/>
                                        • Unpredictable future hypotheticals.<br/>
                                        • Past decisions that cannot be rewritten.
                                    </div>
                                </div>
                                """),
                                unsafe_allow_html=True
                            )
                        if st.button(f"💬 Send to MoodMentor AI Coach for a tailored plan", key="btn_send_worry_to_chat", use_container_width=True):
                            st.session_state.chat_history.append({
                                "role": "user",
                                "content": f"I am dealing with this stress: \"{w_res}\". Can you give me a structured step-by-step action plan to navigate it?"
                            })
                            st.rerun()

                with tool_tab3:
                    st.markdown("**Quick Check-In: How is your mental bandwidth and energy right now?**")
                    chk_cols = st.columns(5)
                    mood_options = [
                        ("😄 Energized", "Positive vitality! Great time for creative tasks.", "🌟 General Wellness"),
                        ("🙂 Focused & Calm", "Balanced baseline. Maintain steady pacing.", "⚡ Focus & Deep Work"),
                        ("😐 Neutral / Routine", "Standard energy. Take regular water breaks.", "🌿 Mindfulness & Habits"),
                        ("😟 Stressed / Anxious", "Tension detected. Let's do a calming reset.", "🌬️ Calm & Anxiety Reset"),
                        ("😔 Depleted / Sad", "Low energy. Be gentle with your bandwidth.", "🌙 Sleep & Night Wind-Down"),
                    ]
                    for idx, (m_label, m_desc, rec_track) in enumerate(mood_options):
                        with chk_cols[idx]:
                            if st.button(m_label, use_container_width=True, key=f"mood_pulse_{idx}"):
                                st.success(f"Noted: {m_desc}")
                                st.info(f"💡 Recommended Focus Track: **{rec_track}**")

            # --- Chat Message Thread & Empty State ---
            try:
                chat_container = st.container(height=480)
            except (TypeError, AttributeError):
                chat_container = st.container()
            with chat_container:
                if not st.session_state.chat_history:
                    st.markdown(
                        clean_html(f"""
                        <div style='text-align:center; padding:24px 16px 12px 16px; max-width:640px; margin:0 auto;'>
                            <div style='width:60px; height:60px; background:linear-gradient(135deg, {ACCENT_PURPLE_LIGHT}, #E0E7FF); border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:30px; margin:0 auto 12px auto; box-shadow:0 8px 24px rgba(108,92,231,0.15);'>
                                🧠
                            </div>
                            <div style='font-size:24px; font-weight:800; color:{TEXT_MAIN}; margin-bottom:6px;'>
                                What's on your mind today?
                            </div>
                            <div style='font-size:13.5px; color:{TEXT_MUTED}; line-height:1.5; margin-bottom:18px;'>
                                Ask any question to get structured, <b>step-by-step wellness guidance</b>, coping exercises, or workplace pacing strategies.
                            </div>
                        </div>
                        """),
                        unsafe_allow_html=True
                    )

                    # Dynamic Clickable Prompt Starters tailored to active coaching track
                    starters = track_info.get("starters", COACHING_TRACKS["🌟 General Wellness"]["starters"])
                    cp1, cp2 = st.columns(2)
                    for i, starter in enumerate(starters):
                        target_col = cp1 if i % 2 == 0 else cp2
                        with target_col:
                            if st.button(starter, use_container_width=True, key=f"starter_btn_{i}"):
                                clean_prompt = starter.replace("💭 ", "").replace("💼 ", "").replace("🌙 ", "").replace("⚡ ", "").replace("🧘 ", "").replace("🎤 ", "").replace("🛑 ", "").replace("🫁 ", "").replace("👁️ ", "").replace("🧠 ", "").replace("🌊 ", "").replace("⏱️ ", "").replace("🎯 ", "").replace("☕ ", "").replace("📱 ", "").replace("📝 ", "").replace("🛌 ", "").replace("⏰ ", "").replace("🤝 ", "").replace("👔 ", "").replace("🛡️ ", "").replace("⚖️ ", "").replace("🌿 ", "").replace("✨ ", "").replace("🍵 ", "").replace("🌱 ", "").replace("🕊️ ", "").strip()
                                st.session_state.chat_history.append({"role": "user", "content": clean_prompt})
                                st.rerun()
                else:
                    for turn in st.session_state.chat_history:
                        is_assistant = turn["role"] == "assistant"
                        with st.chat_message(turn["role"], avatar="🧠" if is_assistant else "👤"):
                            st.markdown(turn["content"])

                    # Contextual Follow-up suggestion chips when chat is active
                    followup_list = st.session_state.chat_followups
                    if not followup_list and st.session_state.chat_history:
                        last_assistant_msg = ""
                        for t in reversed(st.session_state.chat_history):
                            if t["role"] == "assistant":
                                last_assistant_msg = t["content"]
                                break
                        followup_list = get_wellness_chat_followups(
                            st.session_state.chat_history[-1]["content"],
                            last_assistant_msg,
                            track=track_info["tag"]
                        )

                    if followup_list:
                        st.markdown("<div style='margin-top:16px; margin-bottom:6px; font-size:12px; font-weight:700; color:#718096;'>💡 Suggested Follow-Up Actions:</div>", unsafe_allow_html=True)
                        fu_cols = st.columns(len(followup_list[:4]))
                        for idx, fu_text in enumerate(followup_list[:4]):
                            with fu_cols[idx]:
                                if st.button(fu_text, use_container_width=True, key=f"dynamic_fu_{idx}"):
                                    clean_fu = fu_text.replace("🌬️ ", "").replace("👁️ ", "").replace("💡 ", "").replace("📋 ", "").replace("🌙 ", "").replace("📝 ", "").replace("🧘 ", "").replace("☕ ", "").replace("✉️ ", "").replace("🤝 ", "").replace("⏱️ ", "").replace("⚡ ", "").replace("🎯 ", "").replace("🧠 ", "").replace("🎤 ", "").replace("🫁 ", "").replace("💬 ", "").replace("🪑 ", "").replace("🔍 ", "").replace("🔄 ", "").strip()
                                    st.session_state.chat_history.append({"role": "user", "content": clean_fu})
                                    st.rerun()

            # --- Chat Input & Disclaimer ---
            placeholder_text = f"Ask MoodMentor AI ({track_info['badge']}) any question for a step-by-step plan..."
            user_msg = st.chat_input(placeholder_text)
            if user_msg:
                st.session_state.chat_history.append({"role": "user", "content": user_msg})
                st.rerun()

            st.markdown(
                clean_html("""
                <div style='font-size:11.5px; color:#A0AEC0; text-align:center; margin-top:8px;'>
                    MoodMentor AI is an emotional wellness support companion and is not a substitute for clinical medical services.
                </div>
                """),
                unsafe_allow_html=True
            )
            st.markdown("</div>", unsafe_allow_html=True)

        elif section == "Face Emotion AI":
            st.markdown('<div class="mm-card">', unsafe_allow_html=True)
            st.subheader("📷 Facial Emotion Scanner & Uploader")
            st.caption("Capture a photo using your camera or upload any facial image file to analyze expressions in real-time using DeepFace.")

            col_input, col_sens = st.columns([1.2, 1])
            with col_input:
                input_method = st.radio("Choose input method:", ["Capture via Camera", "Upload Image File"], horizontal=True)
            with col_sens:
                sensitivity_mode = st.selectbox(
                    "🎯 Emotion Sensitivity Calibration:",
                    [
                        "🎯 Balanced Dynamic (Recommended)",
                        "🔍 High Sensitivity (Micro-Expressions)",
                        "⚡ Standard (Raw Model Output)"
                    ],
                    help="Calibrates neural network weights to prevent over-predicting Neutral/Happy and accurately capture subtle sadness, stress, anger, fear, and surprise."
                )

            target_image = None
            if input_method == "Capture via Camera":
                target_image = st.camera_input("Take a picture")
            else:
                target_image = st.file_uploader("Upload any facial photo", type=["jpg", "jpeg", "png"])

            if target_image is not None:
                st.image(target_image, caption="Selected Image for Analysis", width=300)
                if st.button("Run Facial Emotion Analysis", type="primary"):
                    with st.spinner("Analyzing facial expression with DeepFace & Micro-Contrast Enhancement..."):
                        try:
                            from deepface import DeepFace
                            import numpy as np
                            from PIL import Image
                            import gc

                            image = Image.open(target_image)
                            if image.mode == "RGBA":
                                image = image.convert("RGB")

                            # Downscale high-resolution images to max 480px to save RAM on Streamlit Cloud
                            image.thumbnail((480, 480))

                            # Apply adaptive contrast enhancement for clearer facial features
                            enhanced_img_array = enhance_facial_image(image)
                            raw_img_array = np.array(image)

                            # Use lightweight opencv / ssd backends to avoid downloading 120MB+ retinaface model and OOM crash
                            detector_backends = ["opencv", "ssd"]
                            analysis = None
                            used_backend = None
                            face_detected = False

                            # Try detection with enhanced image first, then raw image
                            for img_to_try in [enhanced_img_array, raw_img_array]:
                                if face_detected:
                                    break
                                for backend in detector_backends:
                                    try:
                                        result = DeepFace.analyze(
                                            img_to_try,
                                            actions=['emotion'],
                                            detector_backend=backend,
                                            enforce_detection=True
                                        )
                                        if isinstance(result, list):
                                            result = result[0]
                                        analysis = result
                                        used_backend = backend
                                        face_detected = True
                                        break
                                    except ValueError:
                                        continue
                                    except Exception:
                                        continue

                            if not face_detected:
                                result = DeepFace.analyze(
                                    enhanced_img_array,
                                    actions=['emotion'],
                                    detector_backend="opencv",
                                    enforce_detection=False
                                )
                                if isinstance(result, list):
                                    result = result[0]
                                analysis = result
                                used_backend = "opencv (fallback)"

                            raw_emotion_scores = analysis['emotion']
                            dominant_emotion, calibrated_scores, secondary_emotion = calibrate_facial_emotions(
                                raw_emotion_scores, mode=sensitivity_mode
                            )

                            sentiment_mapping = {
                                "Happy": "Amazing", "Neutral": "Normal", "Sad": "Sad",
                                "Angry": "Angry", "Fear": "Sad", "Surprise": "Happy", "Disgust": "Angry"
                            }
                            mapped_mood = sentiment_mapping.get(dominant_emotion, "Normal")

                            confidence_val = float(calibrated_scores[dominant_emotion]) / 100.0
                            save_mood_log(user["id"], mapped_mood, dominant_emotion, confidence_val, f"Face AI ({used_backend}): {dominant_emotion} ({calibrated_scores[dominant_emotion]:.1f}%)", confidence=confidence_val)

                            st.session_state.last_face_image = target_image
                            st.session_state.face_analysis_result = {
                                "dominant_emotion": dominant_emotion,
                                "emotion_scores": calibrated_scores,
                                "raw_scores": {k: float(v) for k, v in raw_emotion_scores.items()},
                                "secondary_emotion": secondary_emotion,
                                "mapped_mood": mapped_mood,
                                "face_detected": face_detected,
                                "backend_used": used_backend,
                                "confidence": float(calibrated_scores[dominant_emotion]),
                                "sensitivity_mode": sensitivity_mode
                            }
                            st.success(f"Facial expression analyzed: **{dominant_emotion}** ({calibrated_scores[dominant_emotion]:.1f}%)")

                            # Explicit garbage collection to free memory
                            gc.collect()

                        except ImportError as err:
                            st.error(f"DeepFace or required dependencies could not be loaded: {err}")
                        except Exception as e:
                            st.error(f"Could not process facial features: {e}.")

            # Render analysis results, suggestions, and chart sorting options if available
            res = st.session_state.get("face_analysis_result")
            if res:
                st.divider()
                dominant_emotion = res["dominant_emotion"]
                emotion_scores = res["emotion_scores"]
                secondary = res.get("secondary_emotion")

                # Show detection quality info and secondary emotion cue
                det_icon = "✅" if res.get("face_detected", True) else "⚠️"
                backend_info = res.get("backend_used", "unknown")
                conf_pct = res.get("confidence", 0)
                sec_text = f" · Secondary: {secondary[0]} ({secondary[1]:.1f}%)" if secondary and secondary[1] >= 15.0 else ""
                
                st.markdown(
                    f"### {det_icon} Detected Expression: **{dominant_emotion}** "
                    f"<span style='font-size:14px;color:#6C757D;'>"
                    f"({conf_pct:.1f}% confidence{sec_text} · {backend_info})</span>",
                    unsafe_allow_html=True
                )

                # --- Tailored Emotion Suggestions & Action Prompts ---
                sug = get_facial_emotion_suggestions(dominant_emotion)
                rec_chart = sug.get("recommended_chart", "📊 Sorted Bar Chart (Score)")
                rec_sort = sug.get("recommended_sort", "Descending (Highest to Lowest)")

                opt1 = sug.get("option_1", {"title": "⚡ Option 1: Action Practice", "points": sug.get("tips", [])[:2]})
                opt2 = sug.get("option_2", {"title": "🌿 Option 2: Mindset & Reflection", "points": sug.get("tips", [])[2:]})
                opt1_points_html = "".join(f"<li style='margin-bottom:6px;'>{p}</li>" for p in opt1["points"])
                opt2_points_html = "".join(f"<li style='margin-bottom:6px;'>{p}</li>" for p in opt2["points"])
                overview_text = sug.get("overview", "Here are personalized wellness options tailored to your detected mood state.")
                theme_text = sug.get("theme", "Emotion Wellness")

                st.markdown(
                    clean_html(f"""
                    <div style='background:{ACCENT_PURPLE_LIGHT}; border:1px solid #D6C7FF; border-radius:18px; padding:24px; margin-bottom:16px;'>
                        <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;'>
                            <div style='font-size:19px; font-weight:800; color:{PRIMARY_PURPLE};'>
                                {sug['title']}
                            </div>
                            <div style='font-size:12px; background:#ffffff; color:{PRIMARY_PURPLE}; padding:4px 12px; border-radius:12px; font-weight:700; border:1px solid #D6C7FF;'>
                                Focus: {theme_text}
                            </div>
                        </div>
                        <div style='font-size:14px; color:{TEXT_MAIN}; line-height:1.6; margin-bottom:18px;'>
                            {overview_text}
                        </div>
                        
                        <div style='display:grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap:14px;'>
                            <div style='background:#ffffff; border:1px solid #EAE6FA; border-radius:14px; padding:16px 18px; box-shadow:0 4px 12px rgba(108,92,231,0.04);'>
                                <div style='font-size:15px; font-weight:800; color:{PRIMARY_PURPLE}; margin-bottom:10px;'>
                                    {opt1['title']}
                                </div>
                                <ul style='margin:0; padding-left:18px; font-size:13.5px; color:#4A5568; line-height:1.6;'>
                                    {opt1_points_html}
                                </ul>
                            </div>
                            
                            <div style='background:#ffffff; border:1px solid #EAE6FA; border-radius:14px; padding:16px 18px; box-shadow:0 4px 12px rgba(108,92,231,0.04);'>
                                <div style='font-size:15px; font-weight:800; color:#2B2D3A; margin-bottom:10px;'>
                                    {opt2['title']}
                                </div>
                                <ul style='margin:0; padding-left:18px; font-size:13.5px; color:#4A5568; line-height:1.6;'>
                                    {opt2_points_html}
                                </ul>
                            </div>
                        </div>
                    </div>
                    """),
                    unsafe_allow_html=True
                )

                if st.button("🔄 Clear / Retake Face Result", type="primary", use_container_width=True):
                    st.session_state.face_analysis_result = None
                    st.session_state.last_face_image = None
                    st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)

        elif section == "Dashboard":
            history_all_raw = get_user_mood_history(user["id"], limit=500)
            if not history_all_raw:
                st.markdown(
                    clean_html("""
                    <div style='background:#ffffff; border-radius:18px; padding:36px; text-align:center; border:1px solid #EAE6FA; box-shadow:0 6px 24px rgba(108,92,231,0.06);'>
                        <div style='font-size:42px; margin-bottom:12px;'>📊</div>
                        <div style='font-size:20px; font-weight:800; color:#1E1E2F;'>No Mood Logs Recorded Yet</div>
                        <div style='font-size:14px; color:#6C757D; max-width:460px; margin:8px auto 20px auto;'>
                            Complete a quick mood check-in, journal entry, or facial scan to see your rich wellness analytics, mood trajectories, and AI coach recommendations.
                        </div>
                    </div>
                    """),
                    unsafe_allow_html=True
                )
            else:
                # --- Filter Header ---
                f_col1, f_col2 = st.columns([2.0, 1.4])
                with f_col1:
                    st.markdown(
                        clean_html(f"""
                        <div style='display:flex; align-items:center; gap:12px; margin-bottom:12px;'>
                            <div style='width:42px; height:42px; background:linear-gradient(135deg, {PRIMARY_PURPLE}, #0984E3); border-radius:12px; display:flex; align-items:center; justify-content:center; font-size:22px; color:#ffffff;'>
                                📊
                            </div>
                            <div>
                                <div style='font-size:20px; font-weight:800; color:{TEXT_MAIN};'>
                                    Personal Wellness & Mood Analytics
                                </div>
                                <div style='font-size:12.5px; color:{TEXT_MUTED};'>
                                    Track emotional resilience, sentiment trajectories, and behavioral rhythms.
                                </div>
                            </div>
                        </div>
                        """),
                        unsafe_allow_html=True
                    )
                with f_col2:
                    filter_range = st.radio(
                        "Time Window",
                        ["Past 7 Days", "Past 30 Days", "Past 90 Days", "All Time"],
                        index=1,
                        horizontal=True,
                        label_visibility="collapsed"
                    )

                # Filter history by selected range
                today = date.today()
                if filter_range == "Past 7 Days":
                    cutoff = today - pd.Timedelta(days=7)
                    history = [h for h in history_all_raw if h["mood_date"] >= cutoff]
                elif filter_range == "Past 30 Days":
                    cutoff = today - pd.Timedelta(days=30)
                    history = [h for h in history_all_raw if h["mood_date"] >= cutoff]
                elif filter_range == "Past 90 Days":
                    cutoff = today - pd.Timedelta(days=90)
                    history = [h for h in history_all_raw if h["mood_date"] >= cutoff]
                else:
                    history = history_all_raw

                if not history:
                    history = history_all_raw

                # --- 4 Executive KPI Metric Cards ---
                pos_count = sum(1 for h in history if h["sentiment"] in ("Amazing", "Happy", "Very Happy", "Positive"))
                tot_count = len(history)
                overall_score = int(100 * pos_count / tot_count) if tot_count > 0 else 0

                counts = {label: 0 for label in MOOD_LABELS}
                for h in history:
                    if h["sentiment"] in counts:
                        counts[h["sentiment"]] += 1
                dom_mood = max(counts, key=counts.get) if any(counts.values()) else "Neutral"
                dom_style = style_for(dom_mood)

                day_set = {h["mood_date"] for h in history_all_raw}
                streak = 0
                day_ptr = today
                if day_ptr not in day_set:
                    day_ptr = date.fromordinal(day_ptr.toordinal() - 1)
                while day_ptr in day_set:
                    streak += 1
                    day_ptr = date.fromordinal(day_ptr.toordinal() - 1)

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    status_badge = "High Morale ✨" if overall_score >= 60 else ("Balanced ⚖️" if overall_score >= 35 else "Needs Care 💙")
                    metric_tile("Wellness Index", f"{overall_score}%", status_badge)
                with m2:
                    metric_tile("Dominant Mood", f"{dom_style['emoji']} {dom_mood}", f"{counts[dom_mood]} times ({int(100*counts[dom_mood]/max(1, tot_count))}%)")
                with m3:
                    metric_tile("Total Check-Ins", f"{tot_count} Logs", f"In {filter_range}")
                with m4:
                    metric_tile("Active Streak", f"{streak} Days", "Consecutive Check-ins")

                st.write("")

                # --- Main Visual Analytics Grid ---
                c_chart1, c_chart2 = st.columns([1.1, 1.3])
                with c_chart1:
                    st.markdown("<div style='font-size:14px; font-weight:800; color:#1E1E2F; margin-bottom:8px;'>🍩 Emotional State Distribution</div>", unsafe_allow_html=True)
                    fig_donut = donut_chart(counts, size=3.8)
                    if fig_donut:
                        show_pyplot(fig_donut)
                    else:
                        st.bar_chart(counts)

                with c_chart2:
                    st.markdown("<div style='font-size:14px; font-weight:800; color:#1E1E2F; margin-bottom:8px;'>📈 Mood & Valence Trajectory Over Time</div>", unsafe_allow_html=True)
                    by_date = {}
                    for h in reversed(history):
                        d = str(h["mood_date"])
                        by_date.setdefault(d, []).append(MOOD_TO_NUM.get(h["sentiment"], 0))
                    trend = {d: sum(v) / len(v) for d, v in by_date.items()}
                    fig_trend = render_dashboard_trend_chart(trend)
                    if fig_trend:
                        show_pyplot(fig_trend)
                    else:
                        st.line_chart(trend)

                # --- Secondary Row: Day-of-Week Rhythm & Balance Breakdown ---
                st.write("")
                c_sub1, c_sub2 = st.columns([1.1, 1.1])
                with c_sub1:
                    st.markdown("<div style='font-size:14px; font-weight:800; color:#1E1E2F; margin-bottom:8px;'>📅 Weekly Check-in Rhythm (Days of Week)</div>", unsafe_allow_html=True)
                    fig_dow = render_day_of_week_chart(history)
                    if fig_dow:
                        show_pyplot(fig_dow)
                    else:
                        st.caption("Not enough logs across the week yet.")

                with c_sub2:
                    st.markdown("<div style='font-size:14px; font-weight:800; color:#1E1E2F; margin-bottom:8px;'>⚖️ Sentiment Ratio Balance</div>", unsafe_allow_html=True)
                    pos_pct = int(100 * pos_count / tot_count) if tot_count else 0
                    neu_count = sum(1 for h in history if h["sentiment"] in ("Normal", "Neutral"))
                    neu_pct = int(100 * neu_count / tot_count) if tot_count else 0
                    distress_count = tot_count - pos_count - neu_count
                    distress_pct = max(0, 100 - pos_pct - neu_pct)

                    st.markdown(
                        clean_html(f"""
                        <div style='background:#FAF9FE; border-radius:14px; padding:16px; border:1px solid #EAE6FA;'>
                            <div style='margin-bottom:12px;'>
                                <div style='display:flex; justify-content:space-between; font-size:12.5px; font-weight:700; color:#007955;'>
                                    <span>😄 Positive & Uplifting</span>
                                    <span>{pos_pct}% ({pos_count})</span>
                                </div>
                                <div style='height:8px; background:#E2E8F0; border-radius:4px; margin-top:4px; overflow:hidden;'>
                                    <div style='width:{pos_pct}%; height:100%; background:#00B894; border-radius:4px;'></div>
                                </div>
                            </div>
                            <div style='margin-bottom:12px;'>
                                <div style='display:flex; justify-content:space-between; font-size:12.5px; font-weight:700; color:#5A49E0;'>
                                    <span>🙂 Neutral & Calm Focus</span>
                                    <span>{neu_pct}% ({neu_count})</span>
                                </div>
                                <div style='height:8px; background:#E2E8F0; border-radius:4px; margin-top:4px; overflow:hidden;'>
                                    <div style='width:{neu_pct}%; height:100%; background:#6C5CE7; border-radius:4px;'></div>
                                </div>
                            </div>
                            <div>
                                <div style='display:flex; justify-content:space-between; font-size:12.5px; font-weight:700; color:#D63031;'>
                                    <span>😟 Tension / Stress / Low</span>
                                    <span>{distress_pct}% ({distress_count})</span>
                                </div>
                                <div style='height:8px; background:#E2E8F0; border-radius:4px; margin-top:4px; overflow:hidden;'>
                                    <div style='width:{distress_pct}%; height:100%; background:#FF7675; border-radius:4px;'></div>
                                </div>
                            </div>
                        </div>
                        """),
                        unsafe_allow_html=True
                    )

                # --- Dynamic AI Coach Insights Card ---
                st.write("")
                if overall_score >= 60:
                    ai_rec_title = "🌟 Strong Emotional Resilience Detected"
                    ai_rec_body = "Your mood logs reflect consistent high energy and positive valence. Continue your regular grounding habits, take active micro-breaks, and sustain this healthy rhythm."
                    ai_rec_tip = "💡 <b>Pro Tip:</b> Anchor what works best for you — whether it is morning journaling or evening walks — to maintain balance during busy project sprints."
                    ai_color = "#00B894"
                    ai_bg = "#F0FDF4"
                elif overall_score >= 35:
                    ai_rec_title = "⚖️ Steady & Stable Baseline"
                    ai_rec_body = "Your emotional state is well-balanced with routine focus. Incorporating structured relaxation and 2-minute breathwork can elevate daytime vitality."
                    ai_rec_tip = "💡 <b>Pro Tip:</b> Try the <b>Box Breathing</b> or <b>Desk Ergonomics</b> tool in Wellness Chat when experiencing mid-day focus fatigue."
                    ai_color = "#6C5CE7"
                    ai_bg = "#FAF9FE"
                else:
                    ai_rec_title = "💙 Gentle Support & Care Recommended"
                    ai_rec_body = "We noticed elevated low or stress logs over recent check-ins. Remember that your well-being comes first — give yourself permission to pace your workload gently."
                    ai_rec_tip = "💡 <b>Recommended Action:</b> Try the <b>1-Min Worry Reframer</b> or connect with our AI Coach in <b>Wellness Chat</b> for guided relief."
                    ai_color = "#D63031"
                    ai_bg = "#FFF5F5"

                st.markdown(
                    clean_html(f"""
                    <div style='background:{ai_bg}; border:1px solid {ai_color}; border-radius:14px; padding:18px 20px;'>
                        <div style='font-size:15px; font-weight:800; color:{ai_color}; display:flex; align-items:center; gap:8px;'>
                            {ai_rec_title}
                        </div>
                        <div style='font-size:13px; color:#2D3748; margin-top:6px; line-height:1.5;'>
                            {ai_rec_body}
                        </div>
                        <div style='font-size:12.5px; color:#4A5568; margin-top:10px; padding-top:8px; border-top:1px dashed #CBD5E0;'>
                            {ai_rec_tip}
                        </div>
                    </div>
                    """),
                    unsafe_allow_html=True
                )

                # --- Recent History & CSV Export Expander ---
                st.write("")
                with st.expander("📜 View Detailed Mood History & Data Export", expanded=False):
                    table_data = [{
                        "Date": str(h["mood_date"]),
                        "Time": h["created_at"].strftime("%H:%M") if h.get("created_at") else "—",
                        "Sentiment": f"{style_for(h['sentiment'])['emoji']} {h['sentiment']}",
                        "Emotion": h.get("emotion") or "—",
                        "Score": f"{h.get('compound_score', 0.0):+.2f}" if h.get("compound_score") is not None else "—",
                        "Journal Entry / Note": (h.get("journal_text") or "Quick Check-in")[:90] + ("..." if len(h.get("journal_text") or "") > 90 else "")
                    } for h in history]

                    df_hist = pd.DataFrame(table_data)
                    st.dataframe(df_hist, use_container_width=True)

                    csv_exp = df_hist.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Mood History (CSV)",
                        data=csv_exp,
                        file_name=f"moodmentor_history_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv"
                    )

    else:
        # Manager section
        section = st.session_state.nav
        if section == "Dashboard":
            history_all = get_all_employee_mood_logs(limit_days=30)
            if not history_all:
                st.info("No employee logs found for the last 30 days.")
            else:
                counts = {label: 0 for label in MOOD_LABELS}
                for h in history_all:
                    if h["sentiment"] in counts:
                        counts[h["sentiment"]] += 1

                pos_count = sum(1 for h in history_all if h["sentiment"] in ("Amazing", "Happy", "Very Happy", "Positive"))
                tot_count = len(history_all)
                team_score = int(100 * pos_count / tot_count) if tot_count > 0 else 0

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    metric_tile("Team Morale Index", f"{team_score}%", "High" if team_score >= 60 else "Attention needed")
                with m2:
                    unique_emps = len({h["username"] for h in history_all})
                    metric_tile("Active Employees", f"{unique_emps}", "Logged this month")
                with m3:
                    metric_tile("Total Submissions", f"{tot_count}", "Past 30 days")
                with m4:
                    dom_m = max(counts, key=counts.get) if any(counts.values()) else "Neutral"
                    metric_tile("Top Team Mood", f"{style_for(dom_m)['emoji']} {dom_m}")

                st.write("")
                c1, c2 = st.columns([1.1, 1.3])
                with c1:
                    st.markdown("<div style='font-size:14px; font-weight:800; color:#1E1E2F; margin-bottom:8px;'>🍩 Team Mood Distribution</div>", unsafe_allow_html=True)
                    fig = donut_chart(counts, size=3.8)
                    if fig:
                        show_pyplot(fig)
                    else:
                        st.bar_chart(counts)
                with c2:
                    st.markdown("<div style='font-size:14px; font-weight:800; color:#1E1E2F; margin-bottom:8px;'>📈 Daily Average Team Valence Trajectory</div>", unsafe_allow_html=True)
                    by_date = {}
                    for h in reversed(history_all):
                        d = str(h["mood_date"])
                        by_date.setdefault(d, []).append(MOOD_TO_NUM.get(h["sentiment"], 0))
                    trend = {d: sum(v) / len(v) for d, v in by_date.items()}
                    fig_trend = render_dashboard_trend_chart(trend)
                    if fig_trend:
                        show_pyplot(fig_trend)
                    else:
                        st.line_chart(trend)
        else:
            st.subheader("📊 Manager Insights & Team Log Feed")
            latest = get_latest_mood_per_employee()
            if latest:
                table_rows = [{
                    "Employee": row["username"], "Email": row["email"],
                    "Date": row["mood_date"], "Time": row["created_at"].strftime("%H:%M") if row.get("created_at") else "",
                    "Mood": f"{style_for(row['sentiment'])['emoji']} {row['sentiment']}",
                    "Emotion": row.get("emotion") or "—",
                } for row in latest]
                st.dataframe(table_rows, use_container_width=True)
            else:
                st.info("No employee mood logs available yet.")

    st.stop()

# ================= DEDICATED AUTHENTICATION PAGE =================
if st.session_state.page == "auth":
    nav_l, nav_r = st.columns([8, 2])
    with nav_l:
        st.markdown(
            clean_html(f"""
            <div style='font-size:24px;font-weight:800;color:{TEXT_MAIN};padding-top:4px;'>
                🧠 Mood<span style='color:{PRIMARY_PURPLE}'>Mentor</span>
            </div>
            """),
            unsafe_allow_html=True,
        )
    with nav_r:
        if st.button("← Back to Home", use_container_width=True):
            st.session_state.page = "welcome"
            st.rerun()

    st.write("")
    left_banner_col, right_form_col = st.columns([1.1, 0.9])

    with left_banner_col:
        st.markdown(
            clean_html("""
            <div class='animated-face-wrapper'>
                <div class='animated-hero-head'>Behind every decision is an <span>emotion</span> you never measured — until now.</div>
                <div class='animated-hero-sub'>Your surveys capture what people say. Your analytics capture what they do. MoodMentor captures what they feel — the hidden signal that drives decisions, engagement, and retention at scale.</div>

                <div style='position:relative; width: 260px; margin: 20px auto;'>
                    <div class='floating-emoji-sidebar'>
                        <div class='floating-pill'>😠</div>
                        <div class='floating-pill'>😐</div>
                        <div class='floating-pill'>😃</div>
                        <div class='floating-pill'>😟</div>
                    </div>
                    <div class='exact-human-stage'>
                        <img src='https://images.unsplash.com/photo-1544005313-94ddf0286df2?auto=format&fit=crop&w=400&q=80' class='human-img-layer human-img-1' alt='Angry Emotion' />
                        <img src='https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?auto=format&fit=crop&w=400&q=80' class='human-img-layer human-img-2' alt='Neutral Emotion' />
                        <img src='https://images.unsplash.com/photo-1534528741775-53994a69daeb?auto=format&fit=crop&w=400&q=80' class='human-img-layer human-img-3' alt='Happy Emotion' />
                        <img src='https://images.unsplash.com/photo-1539571696357-5a69c17a67c6?auto=format&fit=crop&w=400&q=80' class='human-img-layer human-img-4' alt='Sad Emotion' />

                        <div class='exact-hud-box'>
                            <div class='exact-emotion-badge'></div>
                        </div>
                    </div>
                </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

    with right_form_col:
        mode = st.session_state.auth_mode

        if mode == "login":
            st.markdown("<h2 style='font-weight:800;color:#1E1E2F;margin-bottom:2px;'>Welcome Back!</h2>", unsafe_allow_html=True)
            st.markdown("<p style='color:#8C8EA0;font-size:14px;margin-bottom:16px;'>Sign in to your account</p>", unsafe_allow_html=True)

            st.markdown('<div class="auth-container-card">', unsafe_allow_html=True)
            with st.form("login"):
                email = st.text_input("Email", placeholder="Enter your email")
                pw = st.text_input("Password", type="password", placeholder="Enter your password")
                go = st.form_submit_button("Login", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            if go:
                u = get_user(email.strip().lower())
                if not u or not check_pw(pw, u["password_hash"]):
                    st.error("Invalid email or password.")
                elif not u["is_verified"]:
                    st.warning("Verify your email first.")
                    st.session_state.email = u["email"]; goto_auth("verify")
                else:
                    st.session_state.token = make_token(u)
                    st.session_state.page = "dashboard"
                    st.rerun()

            c1, c2 = st.columns(2)
            if c1.button("Sign up", use_container_width=True): goto_auth("signup")
            if c2.button("Forgot password?", use_container_width=True): goto_auth("forgot")

        elif mode == "signup":
            st.markdown("<h2 style='font-weight:800;color:#1E1E2F;margin-bottom:2px;'>Create Account</h2>", unsafe_allow_html=True)
            st.markdown("<p style='color:#8C8EA0;font-size:14px;margin-bottom:16px;'>Start analyzing emotions today</p>", unsafe_allow_html=True)

            st.markdown('<div class="auth-container-card">', unsafe_allow_html=True)
            with st.form("signup"):
                username = st.text_input("Full Name", placeholder="Enter your full name")
                email = st.text_input("Email", placeholder="Enter your email")
                pw = st.text_input("Password", type="password", placeholder="Create password")
                confirm_pw = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                role_label = st.radio("Signing up as:", ["Employee", "Manager"], horizontal=True)
                go = st.form_submit_button("Send OTP", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            if go:
                email = email.strip().lower()
                role = "manager" if role_label == "Manager" else "employee"
                if len(username) < 3:
                    st.error("Username too short.")
                elif not valid_pw(pw):
                    st.error("Password needs 8+ chars, letters and numbers.")
                elif pw != confirm_pw:
                    st.error("Passwords do not match.")
                elif username_taken(username) or get_user(email):
                    st.error("Username or email already in use.")
                else:
                    create_user(username, email, pw, role=role)
                    code = new_otp(); save_otp(email, code, "signup")
                    ok, msg = send_otp(email, code, "signup")
                    if ok:
                        st.session_state.email = email
                        st.success("Check your email for the verification code.")
                        goto_auth("verify")
                    else:
                        st.error(f"Email failed: {msg}")

            if st.button("Already have an account? Login", use_container_width=True): goto_auth("login")

        elif mode == "verify":
            email = st.session_state.email
            st.markdown("<h2 style='font-weight:800;color:#1E1E2F;margin-bottom:2px;'>Verify OTP</h2>", unsafe_allow_html=True)
            st.markdown(f"<p style='color:#8C8EA0;font-size:14px;margin-bottom:16px;'>Enter the 6-digit code sent to {email}</p>", unsafe_allow_html=True)

            st.markdown('<div class="auth-container-card">', unsafe_allow_html=True)
            with st.form("verify"):
                code = st.text_input("Code", max_chars=6, placeholder="Enter 6-digit code")
                go = st.form_submit_button("Verify OTP", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            if go:
                if check_otp(email, code.strip(), "signup"):
                    verify_user(email)
                    st.success("Verified! Please log in.")
                    goto_auth("login")
                else:
                    st.error("Invalid or expired code.")

            if st.button("← Back to login", use_container_width=True): goto_auth("login")

        elif mode == "forgot":
            st.markdown("<h2 style='font-weight:800;color:#1E1E2F;margin-bottom:2px;'>Reset Password</h2>", unsafe_allow_html=True)
            st.markdown("<p style='color:#8C8EA0;font-size:14px;margin-bottom:16px;'>We'll send a code to your email</p>", unsafe_allow_html=True)

            st.markdown('<div class="auth-container-card">', unsafe_allow_html=True)
            with st.form("forgot"):
                email = st.text_input("Your account email", placeholder="Enter your email")
                go = st.form_submit_button("Send Reset Code", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            if go:
                email = email.strip().lower()
                if get_user(email):
                    code = new_otp(); save_otp(email, code, "password_reset")
                    send_otp(email, code, "password_reset")
                st.session_state.email = email
                st.info("If that email exists, a code was sent.")
                goto_auth("reset")

            if st.button("← Back to login", use_container_width=True): goto_auth("login")

        elif mode == "reset":
            email = st.session_state.email
            st.markdown("<h2 style='font-weight:800;color:#1E1E2F;margin-bottom:2px;'>🔄 Set New Password</h2>", unsafe_allow_html=True)
            st.markdown("<p style='color:#8C8EA0;font-size:14px;margin-bottom:16px;'>Create a secure new password</p>", unsafe_allow_html=True)

            st.markdown('<div class="auth-container-card">', unsafe_allow_html=True)
            with st.form("reset"):
                code = st.text_input("Reset code", max_chars=6, placeholder="6-digit reset code")
                pw = st.text_input("New password", type="password", placeholder="Enter new password")
                confirm_pw = st.text_input("Confirm New Password", type="password", placeholder="Re-enter new password")
                go = st.form_submit_button("Reset Password", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            if go:
                if not valid_pw(pw):
                    st.error("Password needs 8+ chars, letters and numbers.")
                elif pw != confirm_pw:
                    st.error("Passwords do not match.")
                elif not check_otp(email, code.strip(), "password_reset"):
                    st.error("Invalid or expired code.")
                else:
                    set_password(email, pw)
                    st.success("Password reset successfully. Please log in.")
                    goto_auth("login")

            if st.button("← Back to login", use_container_width=True): goto_auth("login")

    st.stop()

# ================= LANDING / WELCOME HERO PAGE =================
if st.session_state.page == "welcome":
    nav_left, nav_right = st.columns([8, 2])
    with nav_left:
        st.markdown(
            clean_html(f"""
            <div style='font-size:24px;font-weight:800;color:{TEXT_MAIN};'>
                🧠 Mood<span style='color:{PRIMARY_PURPLE}'>Mentor</span>
            </div>
            """),
            unsafe_allow_html=True,
        )
    with nav_right:
        if st.session_state.token:
            if st.button("Dashboard →", type="primary", use_container_width=True):
                st.session_state.page = "dashboard"
                st.rerun()
        else:
            if st.button("Sign In →", type="primary", use_container_width=True):
                goto_auth("login")

    st.write("")
    st.write("")

    hero_col1, hero_col2 = st.columns([1.1, 0.9])

    with hero_col1:
        st.markdown(
            clean_html(f"""
            <div class='hero-title'>Real-Time<br><span>Emotion Detection</span> AI</div>
            <div class='hero-sub'>
                Explore MoodMentor's Emotion AI platform, compatible with any application built for The Emotion Economy. Track daily wellness, analyze sentiments, and boost productivity.
            </div>
            """),
            unsafe_allow_html=True,
        )

    with hero_col2:
        card_html = (
            "<div class='ai-preview-card'>"
            "<div style='font-size:14px;font-weight:700;margin-bottom:18px;display:flex;justify-content:space-between;align-items:center;'>"
            "<span>LIVE EMOTION STREAM</span>"
            "<span style='color:#00B894;font-size:12px;'>● ACTIVE</span>"
            "</div>"
            "<div class='ai-bar-label'>Happy (82%)</div>"
            "<div class='ai-bar-bg'><div class='ai-bar-fill' style='width:82%;background:#00B894;'></div></div>"
            "<div class='ai-bar-label'>Surprised (45%)</div>"
            "<div class='ai-bar-bg'><div class='ai-bar-fill' style='width:45%;background:#0984E3;'></div></div>"
            "<div class='ai-bar-label'>Neutral (30%)</div>"
            "<div class='ai-bar-bg'><div class='ai-bar-fill' style='width:30%;background:#6C5CE7;'></div></div>"
            "<div class='ai-bar-label'>Sad (5%)</div>"
            "<div class='ai-bar-bg'><div class='ai-bar-fill' style='width:5%;background:#FD79A8;'></div></div>"
            "</div>"
        )
        st.markdown(card_html, unsafe_allow_html=True)

    st.write("")

    safe_col1, safe_col2 = st.columns([1, 1])

    with safe_col1:
        face_tracker_html = (
            "<div class='face-tracker-card'>"
            "<img src='https://images.unsplash.com/photo-1573496359142-b8d87734a5a2?auto=format&fit=crop&w=800&q=80' class='face-tracker-img' alt='Emotion Detection Demo' />"
            "<div class='face-bounding-box'></div>"
            "</div>"
        )
        st.markdown(face_tracker_html, unsafe_allow_html=True)

    with safe_col2:
        st.markdown(
            clean_html("""
            <div class='safe-side-card'>
                <div class='safe-title'>Why this Emotion AI is safe</div>
                <div class='safe-desc'>
                    MoodMentor is designed for private, personal, and secure use only. Emotion processing runs directly inside secure web instances, so your raw image or facial media is never stored or sent to untrusted servers.<br><br>
                    The app enforces user authentication, encrypts personal journal logs, and keeps your results under your strict control. MoodMentor is free from invasive advertising and is engineered to help individuals and teams explore emotional intelligence safely and transparently.
                </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

    st.write("")
    st.divider()

    st.markdown(
        clean_html("""
        <div class='section-heading'>Behind every decision is an <span style='color:#6C5CE7;'>emotion</span> you never measured — until now.</div>
        <div class='section-subheading'>Your surveys capture what people say. Your analytics capture what they do. MoodMentor captures what they feel — the hidden signal that drives decisions, engagement, and retention at scale.</div>
        """),
        unsafe_allow_html=True,
    )

    st.divider()
    st.write("")

    st.markdown("<div class='section-heading'>How does MoodMentor AI work?</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-subheading'>MoodMentor AI analyzes facial expressions, voice tone, and language together to uncover real emotional signals as they happen. By combining these inputs into a unified model, it reveals patterns, intent, and reactions that traditional tools miss.</div>",
        unsafe_allow_html=True,
    )

    how_it_works_html = (
        "<div class='how-it-works-row'>"
        "<div class='step-card-exact'>"
        "<span class='step-badge'>01</span>"
        "<div class='step-title-exact'>Upload</div>"
        "<div class='step-desc-exact'>Upload your video, audio, text, or image data to get started instantly.</div>"
        "</div>"
        "<div class='step-arrow'>→</div>"
        "<div class='step-card-exact'>"
        "<span class='step-badge'>02</span>"
        "<div class='step-title-exact'>Analyze</div>"
        "<div class='step-desc-exact'>Our AI processes your content to detect signals and analyze emotions across all modalities.</div>"
        "</div>"
        "<div class='step-arrow'>→</div>"
        "<div class='step-card-exact'>"
        "<span class='step-badge'>03</span>"
        "<div class='step-title-exact'>Act</div>"
        "<div class='step-desc-exact'>Get clear, unified insights to understand emotions and make better, data-driven decisions.</div>"
        "</div>"
        "</div>"
    )
    st.markdown(how_it_works_html, unsafe_allow_html=True)

    st.write("")
    st.write("")

    st.markdown("<div class='section-heading'>Frequently Asked Questions</div>", unsafe_allow_html=True)
    st.write("")

    faq_col1, faq_col2 = st.columns([1, 1])

    with faq_col1:
        with st.expander("📌 Why MoodMentor?"):
            st.write(
                "In an era of increasing mental health awareness, individuals and organizations face challenges in managing emotional well-being at scale. MoodMentor bridges this gap by analyzing written communication and emotional signals to deliver context-sensitive well-being recommendations using NLP and transformer models."
            )

        with st.expander("How does MoodMentor differentiate itself from other platforms?"):
            st.write(
                "MoodMentor unifies multiple emotion detection channels—including manual daily check-ins, NLP text analysis, journal history tracking, and interactive AI wellness companion chats—into a single seamless, privacy-focused dashboard."
            )

        with st.expander("How accurate is MoodMentor's Emotion AI?"):
            st.write(
                "MoodMentor utilizes state-of-the-art Natural Language Processing (NLP) transformer models and VADER sentiment engines to evaluate compound emotional scores with high context-aware precision across text and voice inputs."
            )

    with faq_col2:
        with st.expander("Can MoodMentor be customized for industry-specific needs?"):
            st.write(
                "Yes! MoodMentor features tailored user roles for both individual employees/students and team managers. Organizational analytics can be adapted for enterprise workplace wellness or academic environment monitoring."
            )

        with st.expander("Is MoodMentor data compliant & secure?"):
            st.write(
                "Absolutely. All user logs are encrypted, authenticated via secure JWT tokens and OTP verification, and stored with strict role-based access control."
            )

        with st.expander("Where can MoodMentor be used across industries?"):
            st.write(
                "MoodMentor is suitable for academic institutions, corporate HR wellness initiatives, personal mental well-being tracking, and remote team health monitoring."
            )

    st.write("")
    st.write("")

    st.divider()
    st.markdown(
        clean_html("""
        <div style='text-align:center; padding: 20px 0;'>
            <div style='font-size: 28px; font-weight: 800; color: #1E1E2F; margin-bottom: 20px;'>Follow Us</div>
            <div style='display:flex; justify-content:center; align-items:center;'>
                <a href='#' class='social-btn' title='LinkedIn'>in</a>
                <a href='#' class='social-btn' title='X / Twitter'>𝕏</a>
                <a href='#' class='social-btn' title='Facebook'>f</a>
            </div>
            <div style='margin-top: 30px; font-size: 13px; color: #6C757D;'>
                © 2026 MoodMentor AI. All rights reserved.
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )
    st.stop()