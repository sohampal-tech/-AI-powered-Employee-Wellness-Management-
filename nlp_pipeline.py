from __future__ import annotations


from __future__ import annotations
import re

_nlp = None
_vader = None
_qwen_model = None
_qwen_tokenizer = None
_bert_emotion_pipeline = None

QWEN_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
BERT_EMOTION_MODEL_NAME = "bhadresh-savani/bert-base-go-emotion"

LANGUAGE_NAMES = {
    "te": "Telugu", "kn": "Kannada", "en": "English", "ta": "Tamil",
    "hi": "Hindi", "ml": "Malayalam", "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati",
    "fr": "French", "de": "German", "es": "Spanish", "pt": "Portuguese",
    "ar": "Arabic", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "ru": "Russian",
}

def _get_stopwords(language_code: str) -> set:
    try:
        import stopwordsiso
        if stopwordsiso.has_lang(language_code):
            return stopwordsiso.stopwords(language_code)
    except Exception:
        pass
    return set()

EMOTION_LABELS = ["Happy", "Sad", "Stress", "Angry", "Fear", "Neutral"]

EMOTION_EMOJI = {
    "Happy": "\U0001F60A", "Sad": "\U0001F622", "Stress": "\U0001F62B",
    "Angry": "\U0001F621", "Fear": "\U0001F628", "Neutral": "\U0001F610",
}

GOEMOTIONS_TO_APP_LABEL = {
    "joy": "Happy", "amusement": "Happy", "excitement": "Happy",
    "love": "Happy", "gratitude": "Happy", "optimism": "Happy",
    "relief": "Happy", "pride": "Happy", "admiration": "Happy",
    "approval": "Happy", "caring": "Happy",
    "sadness": "Sad", "disappointment": "Sad", "grief": "Sad",
    "remorse": "Sad",
    "nervousness": "Stress", "embarrassment": "Stress",
    "confusion": "Stress",
    "anger": "Angry", "annoyance": "Angry", "disgust": "Angry",
    "disapproval": "Angry",
    "fear": "Fear",
    "neutral": "Neutral", "realization": "Neutral", "surprise": "Neutral",
    "curiosity": "Neutral", "desire": "Neutral",
}

import os
import gc

def _get_nlp():
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.blank("en")
            if "sentencizer" not in _nlp.pipe_names:
                _nlp.add_pipe("sentencizer")
        except Exception:
            _nlp = None
    return _nlp

def _get_vader():
    global _vader
    if _vader is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _vader = SentimentIntensityAnalyzer()
        except Exception:
            _vader = None
    return _vader

def _get_qwen():
    global _qwen_model, _qwen_tokenizer
    # Only load heavy in-memory LLM if CUDA GPU is available or explicitly enabled via env var
    # This prevents OOM on constrained cloud environments like Streamlit Cloud (1GB RAM limit)
    enable_heavy_llm = os.getenv("ENABLE_HEAVY_LLM", "0") in ("1", "true", "True")
    if not enable_heavy_llm:
        try:
            import torch
            if not torch.cuda.is_available():
                return None, None
        except Exception:
            return None, None

    if _qwen_model is None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            _qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME)
            _qwen_model = AutoModelForCausalLM.from_pretrained(
                QWEN_MODEL_NAME,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                low_cpu_mem_usage=True
            )
        except Exception:
            _qwen_model, _qwen_tokenizer = None, None
    return _qwen_model, _qwen_tokenizer

def _get_bert_emotion_pipeline():
    global _bert_emotion_pipeline
    enable_heavy_bert = os.getenv("ENABLE_HEAVY_BERT", "0") in ("1", "true", "True")
    if not enable_heavy_bert:
        try:
            import torch
            if not torch.cuda.is_available():
                return None
        except Exception:
            return None

    if _bert_emotion_pipeline is None:
        try:
            import torch
            from transformers import pipeline as hf_pipeline
            _bert_emotion_pipeline = hf_pipeline(
                "text-classification",
                model=BERT_EMOTION_MODEL_NAME,
                top_k=None,
                device=0 if (hasattr(torch, "cuda") and torch.cuda.is_available()) else -1,
            )
        except Exception:
            _bert_emotion_pipeline = None
    return _bert_emotion_pipeline

def _lexicon_fallback_emotion_scores(text: str, compound: float = 0.0) -> dict:
    t = (text or "").lower()
    scores = {label: 0.05 for label in EMOTION_LABELS}
    
    keywords = {
        "Happy": ["happy", "good", "great", "awesome", "love", "joy", "excited", "glad", "wonderful", "enjoy", "positive", "productive", "success", "pleased"],
        "Sad": ["sad", "depressed", "unhappy", "down", "cry", "crying", "grief", "lonely", "hopeless", "disappointed", "sorrow", "miss", "lost", "tired", "exhausted", "hurt", "broken", "wilted"],
        "Stress": ["stress", "stressed", "overwhelm", "pressure", "burnout", "busy", "hectic", "anxious", "deadline", "tension", "heavy", "struggling"],
        "Angry": ["angry", "mad", "furious", "annoyed", "irritated", "frustrated", "hate", "rage", "upset", "unfair", "conflict"],
        "Fear": ["fear", "scared", "afraid", "worried", "panic", "nervous", "dread", "terror", "risk", "threat"],
        "Neutral": ["okay", "fine", "normal", "routine", "regular", "standard", "average", "meeting", "work", "task", "status"]
    }
    
    for emo, kws in keywords.items():
        for kw in kws:
            if kw in t:
                scores[emo] += 0.35
                
    if compound >= 0.10:
        scores["Happy"] += compound * 1.8
        scores["Neutral"] *= max(0.1, 1.0 - compound)
        for neg in ["Sad", "Stress", "Angry", "Fear"]:
            scores[neg] *= max(0.05, 1.0 - compound)
    elif compound <= -0.05:
        abs_c = abs(compound)
        scores["Sad"] += abs_c * 1.5
        scores["Stress"] += abs_c * 0.8
        scores["Angry"] += abs_c * 0.6
        scores["Fear"] += abs_c * 0.4
        scores["Neutral"] *= max(0.05, 1.0 - abs_c * 1.5)
        scores["Happy"] *= max(0.05, 1.0 - abs_c)
    else:
        scores["Neutral"] += 0.65
        
    total = sum(scores.values()) or 1.0
    return {k: round(v / total, 4) for k, v in scores.items()}

def _bert_emotion(text: str, compound: float = 0.0) -> dict:
    classifier = _get_bert_emotion_pipeline()
    if classifier is not None:
        try:
            target_text = text.strip() if text.strip() else "(empty feedback)"
            raw_predictions = classifier(target_text, truncation=True)[0]
            app_scores = {label: 0.0 for label in EMOTION_LABELS}
            for pred in raw_predictions:
                goemotion_label = pred["label"].lower()
                app_label = GOEMOTIONS_TO_APP_LABEL.get(goemotion_label, "Neutral")
                app_scores[app_label] += pred["score"]
            total = sum(app_scores.values()) or 1.0
            app_scores = {label: round(score / total, 4) for label, score in app_scores.items()}
            final_emotion = max(app_scores, key=app_scores.get)
            confidence = app_scores[final_emotion]
            return {"emotion": final_emotion, "scores": app_scores, "confidence": confidence}
        except Exception:
            pass

    app_scores = _lexicon_fallback_emotion_scores(text, compound=compound)
    final_emotion = max(app_scores, key=app_scores.get)
    confidence = app_scores[final_emotion]
    return {"emotion": final_emotion, "scores": app_scores, "confidence": confidence}


def classify_emotion(text: str) -> dict:
    """
    Public wrapper around _bert_emotion for callers that only need emotion
    classification (e.g. evaluate_model.py's benchmark harness) without
    running the full multilingual pipeline. Returns
    {"emotion": <label>, "scores": {label: 0-1, ...}, "confidence": float}.
    """
    return _bert_emotion(text)


def process_employee_feedback(text: str) -> dict:
    nlp = _get_nlp()
    vader = _get_vader()
    
    try:
        import ftfy
        normalized_text = ftfy.fix_text(text)
    except Exception:
        normalized_text = text

    try:
        from langdetect import detect
        language = detect(normalized_text)
    except Exception:
        language = "en"
    detected_language = LANGUAGE_NAMES.get(language, "English")

    try:
        import emoji
        emoji_list = [ch for ch in normalized_text if ch in emoji.EMOJI_DATA]
        # Demojize converts emojis to text (e.g. 😭 -> crying_face) so NLP and VADER understand emoji emotions
        demojized_text = emoji.demojize(normalized_text, delimiters=(" ", " ")).replace("_", " ")
        cleaned_text = emoji.replace_emoji(normalized_text, replace=" ")
    except Exception:
        emoji_list = []
        demojized_text = normalized_text
        cleaned_text = normalized_text

    cleaned_text = re.sub(r"https?://\S+|www\.\S+", " ", cleaned_text)
    cleaned_text = re.sub(r"\S+@\S+", " ", cleaned_text)
    cleaned_text = re.sub(r"@\w+|#\w+", " ", cleaned_text)
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

    demojized_text = re.sub(r"https?://\S+|www\.\S+", " ", demojized_text)
    demojized_text = re.sub(r"\S+@\S+", " ", demojized_text)
    demojized_text = re.sub(r"@\w+|#\w+", " ", demojized_text)
    demojized_text = re.sub(r"\s+", " ", demojized_text).strip()

    analysis_input = demojized_text if demojized_text else cleaned_text

    if nlp is not None:
        doc = nlp(cleaned_text or analysis_input)
        try:
            sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
        except Exception:
            sentences = [s.strip() for s in (cleaned_text or analysis_input).split(".") if s.strip()] or [analysis_input]
        original_tokens = [t.text for t in doc if not t.is_space]
        clean_tokens = [t.text for t in doc if not t.is_punct and not t.is_space and not t.like_num]
    else:
        sentences = [s.strip() for s in (cleaned_text or analysis_input).split(".") if s.strip()] or [analysis_input]
        original_tokens = (cleaned_text or analysis_input).split()
        clean_tokens = [t for t in original_tokens if t.isalnum()]

    selected_stopwords = _get_stopwords(language)
    filtered_tokens = [t for t in clean_tokens if t.lower() not in selected_stopwords]
    final_preprocessed_text = " ".join(filtered_tokens) or analysis_input

    try:
        from deep_translator import GoogleTranslator
        translated_text = GoogleTranslator(source="auto", target="en").translate(analysis_input)
    except Exception:
        translated_text = analysis_input

    if nlp is not None:
        english_doc = nlp(translated_text)
        lemmas = [t.lemma_ if t.lemma_ else t.text for t in english_doc if not t.is_space]
        lemmatized_text = " ".join(lemmas)
    else:
        lemmatized_text = translated_text

    if vader is not None:
        # VADER evaluates translated text + emojis for complete sentiment polarity
        sentiment_scores = vader.polarity_scores(translated_text)
        compound_score = sentiment_scores["compound"]
    else:
        sentiment_scores = {"compound": 0.0, "pos": 0.0, "neu": 1.0, "neg": 0.0}
        compound_score = 0.0

    if compound_score >= 0.05:
        final_sentiment = "Positive \U0001F60A"
    elif compound_score <= -0.05:
        final_sentiment = "Negative \U0001F614"
    else:
        final_sentiment = "Neutral \U0001F610"

    bert_result = _bert_emotion(translated_text, compound=compound_score)
    emotion_scores = dict(bert_result["scores"])
    final_emotion_label = bert_result["emotion"]

    # --- Calibrate Emotion Matrix & Suppress Neutral Discrepancy ---
    if compound_score <= -0.05:
        abs_c = abs(compound_score)
        # Strongly suppress Neutral and Happy when sentiment is negative
        neutral_factor = max(0.02, (1.0 - abs_c) ** 2)
        happy_factor = max(0.01, (1.0 - abs_c) ** 2)
        emotion_scores["Neutral"] = emotion_scores.get("Neutral", 0.0) * neutral_factor
        emotion_scores["Happy"] = emotion_scores.get("Happy", 0.0) * happy_factor
        
        # Determine dominant negative emotion
        neg_candidates = {k: emotion_scores.get(k, 0.0) for k in ["Sad", "Stress", "Angry", "Fear"]}
        best_neg = max(neg_candidates, key=neg_candidates.get) if max(neg_candidates.values()) > 0.0 else "Sad"
        
        # Allocate boost to negative emotions, favoring the primary negative emotion
        boost_amount = abs_c * 0.85
        emotion_scores[best_neg] = emotion_scores.get(best_neg, 0.0) + boost_amount
        
        for k in ["Sad", "Stress", "Angry", "Fear"]:
            if k != best_neg:
                emotion_scores[k] = emotion_scores.get(k, 0.0) * (1.0 + abs_c * 0.5)

    elif compound_score >= 0.05:
        c = compound_score
        # Strongly suppress Neutral and negative emotions when sentiment is positive
        neutral_factor = max(0.02, (1.0 - c) ** 2)
        neg_factor = max(0.01, (1.0 - c) ** 2)
        emotion_scores["Neutral"] = emotion_scores.get("Neutral", 0.0) * neutral_factor
        for neg_emo in ["Sad", "Stress", "Angry", "Fear"]:
            emotion_scores[neg_emo] = emotion_scores.get(neg_emo, 0.0) * neg_factor
            
        boost_amount = c * 0.85
        emotion_scores["Happy"] = emotion_scores.get("Happy", 0.0) + boost_amount

    # Re-normalize emotion_scores to strictly sum to 1.0 (100%)
    tot = sum(emotion_scores.values()) or 1.0
    emotion_scores = {k: round(v / tot, 4) for k, v in emotion_scores.items()}
    
    # Align final label and confidence directly with the highest calibrated bar
    final_emotion_label = max(emotion_scores, key=emotion_scores.get)
    emotion_confidence = emotion_scores[final_emotion_label]

    final_emotion = f"{final_emotion_label} {EMOTION_EMOJI.get(final_emotion_label, '')}"
    return {
        "language_code": language,
        "detected_language": detected_language,
        "normalized_text": normalized_text,
        "cleaned_text": cleaned_text,
        "sentences": sentences,
        "original_tokens": original_tokens,
        "filtered_tokens": filtered_tokens,
        "emoji_list": emoji_list,
        "final_preprocessed_text": final_preprocessed_text,
        "translated_text": translated_text,
        "lemmatized_text": lemmatized_text,
        "sentiment_scores": sentiment_scores,
        "final_sentiment": final_sentiment,
        "emotion_scores": emotion_scores,
        "final_emotion": final_emotion,
        "final_emotion_label": final_emotion_label,
        "emotion_confidence": emotion_confidence,
    }

CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end my life", "want to die", "self harm",
    "self-harm", "hurt myself", "not worth living", "no reason to live",
]
CRISIS_MESSAGE = (
    "I'm really glad you reached out, and I want to make sure you get support "
    "beyond what I can offer here. If you're in immediate danger, please contact "
    "your local emergency number right now. You can also reach a crisis line: "
    "in India, AASRA is available at +91-9820466726 (24/7). If you're outside "
    "India, please look up a local crisis helpline or talk to a trusted person "
    "or your HR/EAP contact. You don't have to go through this alone."
)
WELLNESS_SYSTEM_PROMPT = (
    "You are a supportive workplace wellness assistant for employees. "
    "Your role is to listen, validate feelings, and offer general, gentle "
    "coping suggestions (like breathing exercises, taking a short break, "
    "or talking to a trusted colleague or manager). "
    "You are NOT a therapist or doctor: never diagnose any condition, never "
    "claim expertise you don't have, and never give medical or medication "
    "advice. If the employee describes something serious (ongoing crisis, "
    "self-harm, harming others), gently encourage them to contact a mental "
    "health professional, their HR/EAP program, or a crisis helpline. "
    "Keep replies short (2-4 sentences), warm, and non-judgmental. "
    "Avoid clinical labels and avoid being preachy or repetitive."
)

def _contains_crisis_language(text: str) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in CRISIS_KEYWORDS)

AVAILABLE_FACIAL_CHART_TYPES = [
    "📊 Sorted Bar Chart (Score)",
    "🍩 Emotion Distribution Donut Chart",
    "🕸️ Facial Emotion Profile Radar Chart",
    "🏷️ Categorized Sentiment Grouping",
    "📉 Micro-Expression Delta (Deviation)",
    "🔥 Emotional Intensity & Valence Thermometer",
]

AVAILABLE_FACIAL_SORT_OPTIONS = [
    "Descending (Highest to Lowest)",
    "Ascending (Lowest to Highest / Micro-Cues First)",
    "By Valence (Positive ➔ Neutral ➔ Negative)",
    "By Arousal / Intensity (High ➔ Low Energy)",
    "Alphabetical (A to Z)",
]

SORTING_EXPLANATIONS = {
    "Descending (Highest to Lowest)": "Ranks dominant expressions first to immediately highlight your strongest active emotional state.",
    "Ascending (Lowest to Highest / Micro-Cues First)": "Surfaces subtle micro-expressions and underlying feelings that may be masked by a calm baseline.",
    "By Valence (Positive ➔ Neutral ➔ Negative)": "Groups emotions by positive wellbeing vs distress to give a clear happiness and valence balance.",
    "By Arousal / Intensity (High ➔ Low Energy)": "Orders moods by physiological tension and adrenaline to gauge mental fatigue and agitation.",
    "Alphabetical (A to Z)": "Standard alphabetical layout for structured reference and tracking across multiple scans."
}

CHART_EXPLANATIONS = {
    "📊 Sorted Bar Chart (Score)": "Clean horizontal ranking showing exact confidence percentages for all 7 primary emotions.",
    "🍩 Emotion Distribution Donut Chart": "Circular proportional breakdown emphasizing dominant emotion shares and overall balance.",
    "🕸️ Facial Emotion Profile Radar Chart": "Multidimensional web visualizing your full emotional spectrum across all 7 axes.",
    "🏷️ Categorized Sentiment Grouping": "Aggregated grouping into Positive, Neutral, and Distress / High-Stress categories.",
    "📉 Micro-Expression Delta (Deviation)": "Highlights deviations (±Δ%) from a 14.3% uniform baseline to isolate acute micro-cues.",
    "🔥 Emotional Intensity & Valence Thermometer": "Dual-panel view tracking both the 7 emotion scores and your Valence Index & Activation Tension."
}

EMOTION_WELLNESS_KNOWLEDGE = {
    "Happy": {
        "title": "🧠 Happy & Uplifted Expression Insights",
        "theme": "Positive Energy & High Momentum",
        "overview": "Your face reflects vitality and positive mood. Channel this high motivation to conquer creative challenges or support your peers.",
        "option_1": {
            "title": "⚡ Option 1: Momentum & Creative Sprint",
            "points": [
                "Tackle your most demanding or creative problem while enthusiasm is peaked.",
                "Share positive feedback, encouragement, or appreciation with a teammate."
            ]
        },
        "option_2": {
            "title": "🌿 Option 2: Gratitude & Mindfulness Anchor",
            "points": [
                "Take a 2-minute pause to savor what went well today and write it down.",
                "Take a short walk to maintain your energized, focused state."
            ]
        }
    },
    "Sad": {
        "title": "🧠 Sad / Low Energy Expression Insights",
        "theme": "Emotional Depletion & Recovery Need",
        "overview": "Signs of fatigue or low mood detected. Give yourself permission to slow down, reset your mental bandwidth, and recharge.",
        "option_1": {
            "title": "🧘 Option 1: Gentle Physical Reset & Breathing",
            "points": [
                "Step away from your workstation and practice 5 deep, calming diaphragmatic breaths.",
                "Hydrate with a glass of water or warm tea, and do a gentle shoulder stretch."
            ]
        },
        "option_2": {
            "title": "🛡️ Option 2: Workload Pacing & Support",
            "points": [
                "Re-prioritize today's to-do list: defer non-urgent tasks to avoid overwhelm.",
                "Reach out to a trusted peer or friend for a brief supportive conversation."
            ]
        }
    },
    "Angry": {
        "title": "🧠 High-Tension / Frustration Expression Insights",
        "theme": "Arousal & Stress De-escalation",
        "overview": "Signs of acute tension or frustration detected. Creating physical and mental space helps reset your nervous system.",
        "option_1": {
            "title": "🧊 Option 1: Physiological Cool-Down",
            "points": [
                "Take a 5-minute brisk walk outside or away from your desk.",
                "Try 4-7-8 breathing (Inhale for 4s, Hold for 7s, Exhale slowly for 8s)."
            ]
        },
        "option_2": {
            "title": "📝 Option 2: Cognitive Buffer & Reframing",
            "points": [
                "Delay sending contentious messages or making hasty decisions for 30 minutes.",
                "Jot down your exact friction points on paper, then plan an objective next step."
            ]
        }
    },
    "Fear": {
        "title": "🧠 Anxious / Apprehensive Expression Insights",
        "theme": "Stress Overwhelm & Grounding Need",
        "overview": "Subtle signs of worry or stress detected. Anchoring yourself in the present moment restores focus and calm.",
        "option_1": {
            "title": "🌱 Option 1: 5-4-3-2-1 Sensory Grounding",
            "points": [
                "Notice 5 things you see, 4 you feel, 3 you hear, 2 you smell, and 1 you taste.",
                "Drop your shoulders, unclench your jaw, and loosen your posture."
            ]
        },
        "option_2": {
            "title": "📋 Option 2: Micro-Task Breakdown",
            "points": [
                "Break large intimidating tasks into manageable 10-minute micro-goals.",
                "Focus exclusively on completing just the single next easiest step."
            ]
        }
    },
    "Neutral": {
        "title": "🧠 Calm & Focused Expression Insights",
        "theme": "Equilibrium & Balanced State",
        "overview": "Your emotional state is steady, calm, and grounded. This is an ideal state for deep work, planning, and habit building.",
        "option_1": {
            "title": "🎯 Option 1: Deep Work Immersion",
            "points": [
                "Set a 25-minute uninterrupted Pomodoro timer for complex problem solving.",
                "Silence unnecessary notifications to maximize high-efficiency focus."
            ]
        },
        "option_2": {
            "title": "💧 Option 2: Ergonomic & Health Check-in",
            "points": [
                "Check your posture, adjust your screen height, and hydrate.",
                "Review your primary 3 goals for the remainder of the workday."
            ]
        }
    },
    "Surprise": {
        "title": "🧠 High-Alertness / Surprise Expression Insights",
        "theme": "Cognitive Shift & Information Digest",
        "overview": "Alertness or unexpected stimulus detected. Taking a moment to process new inputs helps you respond thoughtfully.",
        "option_1": {
            "title": "🔍 Option 1: Information Digest & Pause",
            "points": [
                "Take a 2-minute pause before reacting or responding to recent updates.",
                "Objectively verify key facts before formulating an action plan."
            ]
        },
        "option_2": {
            "title": "💡 Option 2: Adaptive Strategy & Alignment",
            "points": [
                "Identify any unexpected opportunities or pivot points created today.",
                "Align with your teammates to ensure shared clarity on changes."
            ]
        }
    },
    "Disgust": {
        "title": "🧠 Discontent / Friction Expression Insights",
        "theme": "Workplace Friction & Environment Alignment",
        "overview": "Discomfort or task resistance detected. Addressing the root friction point restores comfort and clarity.",
        "option_1": {
            "title": "🧹 Option 1: Workspace & Digital Reset",
            "points": [
                "Declutter your immediate desk area and close unused browser tabs.",
                "Switch to a refreshing, low-friction task for 15 minutes."
            ]
        },
        "option_2": {
            "title": "🤝 Option 2: Constructive Solution Framing",
            "points": [
                "Pinpoint what specific process or communication caused discomfort.",
                "Frame a clear, constructive suggestion to resolve the issue."
            ]
        }
    }
}

def get_facial_emotion_suggestions(emotion: str) -> dict:
    emo_clean = (emotion or "Neutral").capitalize()
    if emo_clean not in EMOTION_WELLNESS_KNOWLEDGE:
        emo_clean = "Neutral"
    
    data = EMOTION_WELLNESS_KNOWLEDGE[emo_clean]
    
    # Combined tips for fallback compatibility
    tips = data["option_1"]["points"] + data["option_2"]["points"]
    
    return {
        "title": data["title"],
        "theme": data["theme"],
        "overview": data["overview"],
        "option_1": data["option_1"],
        "option_2": data["option_2"],
        "tips": tips,
        "recommended_chart": "📊 Sorted Bar Chart (Score)",
        "recommended_sort": "Descending (Highest to Lowest)",
        "chart_suggestion_reason": f"Recommended visualization for {emo_clean} emotional profile.",
        "secondary_chart": "🍩 Emotion Distribution Donut Chart"
    }

COACHING_TRACKS = {
    "🌟 General Wellness": {
        "tag": "General",
        "badge": "AI Wellness Coach",
        "description": "Empathetic workplace mental wellness, coping strategies & emotional support",
        "starters": [
            "💭 How to stop overthinking & calm my mind?",
            "💼 Managing workload stress & boundaries",
            "🌙 How to improve sleep & evening wind-down?",
            "⚡ How to beat procrastination & focus?",
            "🧘 Guide me through a 2-minute calming reset",
            "🎤 How to overcome presentation anxiety & nerves?"
        ]
    },
    "🌬️ Calm & Anxiety Reset": {
        "tag": "AnxietyReset",
        "badge": "Calm & Grounding Specialist",
        "description": "Rapid physiological de-escalation, panic relief, and breathing anchors",
        "starters": [
            "🌬️ Guide me through Box Breathing (4x4x4x4)",
            "🫁 How to do the 4-7-8 parasympathetic breath?",
            "🛑 I feel acute panic or racing heart right now",
            "👁️ Guide me through 5-4-3-2-1 sensory grounding",
            "🧠 How to stop catastrophic worry spirals?",
            "🌊 3-minute somatic reset for nervous tension"
        ]
    },
    "⚡ Focus & Deep Work": {
        "tag": "Focus",
        "badge": "Productivity & Focus Coach",
        "description": "Beat procrastination, manage executive friction, and structure deep work",
        "starters": [
            "⚡ How to overcome intense task paralysis & friction?",
            "⏱️ Guide me through a structured Pomodoro sprint",
            "🎯 How to choose my #1 essential task for today?",
            "🧠 ADHD-friendly strategies for cognitive overload",
            "☕ Beating the 2:30 PM afternoon brain fog slump",
            "📱 How to build a distraction-free digital bubble?"
        ]
    },
    "🌙 Sleep & Night Wind-Down": {
        "tag": "Sleep",
        "badge": "Sleep Hygiene Specialist",
        "description": "Restorative evening routines, circadian pacing, and bedtime brain dumps",
        "starters": [
            "🌙 Explain the 10-3-2-1 science-backed sleep protocol",
            "📝 How to do an evening 'brain-dump' journal?",
            "🛌 I am in bed and my mind won't stop racing",
            "🧘 Guide me through a bedtime progressive body scan",
            "☕ What is the ideal daily caffeine cutoff time?",
            "⏰ How to stop waking up exhausted and groggy?"
        ]
    },
    "💼 Workplace & Boundaries": {
        "tag": "Workplace",
        "badge": "Workplace Dynamics Coach",
        "description": "Boundary setting, difficult conversations, burnout prevention & saying No",
        "starters": [
            "🛑 Word-for-word script to politely say 'No' to extra work",
            "🤝 How to use SBI framework for difficult peer feedback",
            "👔 How to talk to my manager about impending burnout",
            "🛡️ How to handle micromanagement constructively",
            "⚖️ Establishing non-negotiable work-life boundary hours",
            "🎤 Imposter syndrome in leadership & team meetings"
        ]
    },
    "🌿 Mindfulness & Habits": {
        "tag": "Mindfulness",
        "badge": "Mindfulness & Habits Coach",
        "description": "Daily micro-routines, gratitude anchors, and sustainable mental resilience",
        "starters": [
            "🌿 5-minute morning grounding routine before screens",
            "✨ How to practice specific 3-item daily gratitude",
            "🍵 Mindful tea / coffee break micro-exercise",
            "🧘 Desk ergonomics & 5-minute tension relief",
            "🌱 How to build atomic wellness micro-habits",
            "🕊️ Evening reflection and letting go of unfinished work"
        ]
    }
}

def get_wellness_chat_followups(message: str, reply: str, track: str = "General") -> list[str]:
    """Generates 3-4 dynamic, contextually intelligent follow-up suggestions for instant 1-click continuation."""
    combined = (message + " " + reply).lower()
    
    if any(k in combined for k in ["breath", "box breathing", "4-7-8", "panic", "heart racing", "calm down", "grounding"]):
        return [
            "🌬️ Guide me through Box Breathing step-by-step",
            "👁️ How does 5-4-3-2-1 sensory grounding work?",
            "💡 Give me a 30-second quick summary",
            "📋 Give me a printable daily calming checklist"
        ]
    elif any(k in combined for k in ["sleep", "insomnia", "bedtime", "10-3-2-1", "wake up", "night"]):
        return [
            "🌙 What is the 10-3-2-1 sleep rule in detail?",
            "📝 How to do an effective bedtime brain dump?",
            "🧘 Guide me through a 2-minute bedtime body scan",
            "☕ What should I do if I wake up in the middle of the night?"
        ]
    elif any(k in combined for k in ["workload", "burnout", "boundary", "saying no", "coworker", "manager", "boss", "conflict"]):
        return [
            "✉️ Give me an email script to set boundaries with my manager",
            "🤝 How to handle a difficult peer without getting angry",
            "📋 3-step workload triage framework",
            "💡 Give me a 1-minute key takeaway summary"
        ]
    elif any(k in combined for k in ["focus", "procrastinat", "pomodoro", "distract", "adhd", "deep work", "slump"]):
        return [
            "⏱️ How to set up a 25-minute Pomodoro sprint",
            "⚡ Give me the '5-Minute Rule' for starting hard tasks",
            "🎯 How to eliminate digital multitasking tabs",
            "🧠 ADHD hacks for workplace task paralysis"
        ]
    elif any(k in combined for k in ["presentation", "imposter", "meeting", "speaking", "nervous", "self-doubt"]):
        return [
            "🎤 Give me the 3-Anchor outline formula",
            "🫁 What is the Double-Inhale physiological sigh?",
            "💬 Verbatim script for speaking up when unprepared",
            "💡 Give me a 30-second confidence booster"
        ]
    elif any(k in combined for k in ["ergonomic", "neck", "back pain", "stretch", "posture", "eye strain"]):
        return [
            "🧘 Guide me through 3 seated desk stretches",
            "👁️ What is the 20-20-20 rule for eye fatigue?",
            "🪑 Ideal monitor and chair height setup guide",
            "⚡ 2-minute standing lumbar decompression"
        ]
    else:
        return [
            "🔍 Can you elaborate on Step 2 in more detail?",
            "✉️ Give me a practical template or script for this",
            "📋 Summarize this into a 3-bullet actionable checklist",
            "🔄 What is an alternative evidence-based approach?"
        ]

def _generate_rule_based_wellness_reply(message: str, history: list[dict] | None = None, track: str = "General") -> str:
    """
    Intelligent, empathetic multi-domain wellness and workplace Q&A engine.
    Delivers comprehensive, structured, step-by-step actionable guidance across 35+ domains.
    """
    msg = (message or "").strip()
    msg_lower = msg.lower()

    # --- Multi-Turn Follow-Up Intent Resolution ---
    # 1. User asked for verbatim scripts / email templates
    if any(k in msg_lower for k in ["script", "template", "email", "how do i say", "what to write", "draft a message", "word for word"]):
        return (
            "✉️ **Professional Communication Script & Message Template**\n\n"
            "Here are field-tested professional templates you can adapt immediately:\n\n"
            "### 🔹 Template 1: Pacing Workload & Setting Boundaries with Manager\n"
            "> *\"Hi [Manager Name], I'm currently dedicated to delivering [Project A] and [Project B] with high quality by [Date]. To ensure focus on our core priorities, I'd like to check if we can defer [New Request] to next sprint, or if you'd prefer I shift scope on Project A. What do you recommend?\"*\n\n"
            "### 🔹 Template 2: Politely Declining Non-Essential Tasks / Meetings\n"
            "> *\"Thank you for inviting me to [Initiative/Meeting]. Given my current focus on [Primary Deliverable], I won't be able to contribute actively without impacting deadlines. Please share the key notes or action items, and I'll review asynchronously.\"*\n\n"
            "### 🔹 Template 3: De-escalating Friction with a Colleague\n"
            "> *\"Hi [Colleague Name], thanks for raising your thoughts on [Topic]. I want to make sure we're fully aligned on our deliverables. Could we do a quick 10-minute sync tomorrow morning to align on next steps constructively?\"*\n\n"
            "💡 **Pro-Tip:** Always frame boundaries around protecting the **quality and outcome of key business deliverables**, rather than personal capacity alone."
        )

    # 2. User asked for quick summary / bullet checklist
    if any(k in msg_lower for k in ["checklist", "summarize", "summary", "bullet points", "quick version", "in short", "action list"]):
        return (
            "📋 **Actionable Step-by-Step Wellness Checklist**\n\n"
            "Here is your high-impact, 1-minute execution checklist:\n\n"
            "✅ **1. Immediate Physical Anchor (0–2 Mins):** Drop shoulders, unclench jaw, take 3 slow belly breaths (4s In / 6s Out).\n"
            "✅ **2. Control Triage:** Separate what is strictly within your direct control right now vs. external noise.\n"
            "✅ **3. The 5-Minute Micro-Start:** Pick only the single smallest next physical step and begin without overthinking.\n"
            "✅ **4. Digital Hygiene:** Close unnecessary communication tabs; mute non-critical notifications during deep work.\n"
            "✅ **5. Shutdown Ritual:** Enforce a hard stop at the end of the day to protect restorative sleep and family time.\n\n"
            "💡 **Daily Mantra:** *'Progress over perfection. One focused micro-step at a time.'*"
        )

    # 3. User asked for deep-dive into Step 1, 2, 3, 4, or 5
    if "step 1" in msg_lower or "step 2" in msg_lower or "step 3" in msg_lower or "step 4" in msg_lower or "step 5" in msg_lower or "elaborate" in msg_lower or "more detail" in msg_lower:
        step_num = "2"
        for i in ["1", "2", "3", "4", "5"]:
            if f"step {i}" in msg_lower or f"step-{i}" in msg_lower or f"#{i}" in msg_lower:
                step_num = i
                break
        return (
            f"🔍 **Deep-Dive & Practical Mastery Guide for Step {step_num}**\n\n"
            f"Let's break down Step {step_num} into concrete psychological mechanics and practical execution:\n\n"
            "• **Why This Step is Critical:**\n"
            "  Most workplace overwhelm fails during this transition because cognitive friction is highest at the starting boundary. Executing this step lowers mental resistance by over 70%.\n\n"
            "• **Tactical 3-Minute Action Plan:**\n"
            "  1. **Define the Micro-Threshold:** Make the action so small it feels almost effortless (e.g., writing just 1 sentence, opening 1 doc, doing 3 breaths).\n"
            "  2. **Eliminate Environmental Friction:** Clear physical clutter from your desk space and minimize visual distractions.\n"
            "  3. **Use Somatic Anchoring:** Place both feet flat on the floor, feel the ground beneath you, and commit to 3 minutes of single-task focus.\n\n"
            "• **Common Pitfall to Avoid:**\n"
            "  Do not wait for 'motivation' before starting. In cognitive behavioral psychology, *action precedes motivation*.\n\n"
            "Would you like an example scenario or a guided exercise to put this into practice?"
        )

    # 4. Greetings & Small Talk
    if re.match(r"^(hi|hello|hey|greetings|good\s+(morning|afternoon|evening|day)|howdy|sup)[\s!.]*$", msg_lower):
        return (
            "👋 **Hello! I'm MoodMentor AI**, your dedicated workplace mental wellness companion.\n\n"
            "I'm here to provide structured, **step-by-step guidance** on anything on your mind:\n\n"
            "• **Step 1: Share Your Question or Challenge** (e.g., stress, overthinking, sleep, focus, or difficult workplace moments)\n"
            "• **Step 2: Get Actionable Coping Strategies** (evidence-based CBT reframing, micro-habits, and boundary scripts)\n"
            "• **Step 3: Try Guided Exercises** (Box breathing, 4-7-8, 5-4-3-2-1 sensory grounding, or desk stretches)\n\n"
            "💡 *Tip: Click any starter topic below or type your question in the chat box to begin!*"
        )

    if any(k in msg_lower for k in ["how are you", "who are you", "what can you do", "help me with"]):
        return (
            "🧠 **I'm MoodMentor AI**, your interactive wellness and workplace mental health coach.\n\n"
            "Whenever you ask a question or share how you're feeling, I provide **step-by-step action plans** for:\n\n"
            "• **1. Rapid Stress & Anxiety De-escalation** (breathing, grounding, cognitive reframing)\n"
            "• **2. Overthinking & Nighttime Rumination** (worry-containment, sleep hygiene, brain dumps)\n"
            "• **3. Workload Pacing & Burnout Recovery** (boundary scripts, Pomodoro, prioritization)\n"
            "• **4. Desk Ergonomics & Energy Resets** (posture, eye strain, afternoon slumps)\n"
            "• **5. Interpersonal & Meeting Confidence** (handling conflict, presentation nerves, imposter syndrome)\n\n"
            "What question would you like to explore step by step right now?"
        )

    # 5. Breathing & Instant Calming Techniques
    if any(k in msg_lower for k in ["box breath", "breathing exercise", "breath", "calm breath", "4-7-8", "hyperventilat", "calm down", "heart racing", "calming reset", "2-minute", "reset", "panic", "somatic"]):
        if "4-7-8" in msg_lower:
            return (
                "🌬️ **Step-by-Step Guide: The 4-7-8 Calming Breath (Parasympathetic Nervous Reset)**\n\n"
                "This technique stimulates the vagus nerve, lowers heart rate, and brings immediate mental clarity.\n\n"
                "• **Step 1: Preparation & Posture**\n"
                "  Sit upright with your back supported. Place the tip of your tongue against the ridge behind your upper front teeth. Exhale completely through your mouth with a soft whoosh sound.\n\n"
                "• **Step 2: Inhale Quietly (4 Seconds)**\n"
                "  Close your mouth and inhale smoothly through your nose for a count of **4 seconds**, feeling your belly expand.\n\n"
                "• **Step 3: Hold the Breath (7 Seconds)**\n"
                "  Hold your breath comfortably for **7 seconds**. Keep your neck, jaw, and shoulders relaxed.\n\n"
                "• **Step 4: Slow Exhale (8 Seconds)**\n"
                "  Exhale completely through your mouth for **8 seconds**, releasing all physical tension.\n\n"
                "• **Step 5: Repeat 4 Cycles**\n"
                "  Complete 4 full breath cycles. Notice the gentle warmth and slowing of your heart rate.\n\n"
                "💡 **Key Takeaway:** Practice this twice a day or whenever acute stress spikes to reset your nervous system in under 2 minutes."
            )
        elif any(k in msg_lower for k in ["5-4-3-2-1", "grounding", "senses", "derealiz"]):
            return (
                "👁️ **Step-by-Step Guide: 5-4-3-2-1 Sensory Grounding Technique**\n\n"
                "When anxiety pulls you into the future or spirals of worry, grounding anchors your brain into the safe present physical reality:\n\n"
                "• **5 Things You Can SEE:** Look around and notice 5 specific items (e.g., pattern on a notebook, texture of a desk, light on a wall).\n"
                "• **4 Things You Can TOUCH:** Feel 4 physical textures (e.g., fabric of your shirt, cool surface of your mug, feet on floor).\n"
                "• **3 Things You Can HEAR:** Listen closely for 3 distinct sounds (e.g., computer fan hum, distant traffic, your own steady breath).\n"
                "• **2 Things You Can SMELL:** Notice 2 scents (e.g., coffee aroma, fresh air, wood or paper).\n"
                "• **1 Thing You Can TASTE (or 1 Affirmation):** Notice the taste of cool water, or repeat: *'I am safe, grounded, and present in this moment.'*\n\n"
                "💡 **Key Takeaway:** Sensory activation physically shuts down the hyperactive amygdala and restores prefrontal executive control."
            )
        else:
            return (
                "🧘 **Step-by-Step Guide: 2-Minute Calming Reset & Box Breathing**\n\n"
                "Follow this simple 4-step rhythm to regain calm, focus, and emotional composure:\n\n"
                "• **Step 1: Physical Unclenching (15 Seconds)**\n"
                "  Drop your shoulders away from your ears, unclench your jaw, and let your hands rest openly on your lap.\n\n"
                "• **Step 2: Box Breathing Rhythm (4x4x4x4)**\n"
                "  - **Inhale** slowly through your nose for **4 seconds** ⬆️\n"
                "  - **Hold** your lungs full of air for **4 seconds** ⏸️\n"
                "  - **Exhale** steadily through your mouth for **4 seconds** ⬇️\n"
                "  - **Hold** empty for **4 seconds** ⏸️\n"
                "  *(Repeat for 4 full cycles)*\n\n"
                "• **Step 3: 5-4-3-2-1 Sensory Grounding (30 Seconds)**\n"
                "  Name 3 things you can see around your desk, 2 things you can physically touch, and 1 sound you hear right now.\n\n"
                "• **Step 4: Re-Anchor Your Focus (15 Seconds)**\n"
                "  Take a sip of cool water, take one normal deep breath, and identify the single next step you want to work on.\n\n"
                "💡 **Key Takeaway:** You can do this micro-reset between meetings or during high-pressure deadlines without anyone noticing."
            )

    # 6. Overthinking, Racing Thoughts & Rumination
    if any(k in msg_lower for k in ["overthink", "racing thought", "can't stop thinking", "rumination", "mind is racing", "brain clutter", "head is full", "worry", "worried", "catastroph"]):
        return (
            "💭 **Step-by-Step Guide: How to Stop Overthinking & Calm Your Racing Mind**\n\n"
            "Overthinking occurs when our brain tries to solve unpredictable future outcomes with repetitive loops. Here is how to break the cycle:\n\n"
            "• **Step 1: The 'Name and Tame' Acknowledgment**\n"
            "  Instead of fighting the loop, label it neutrally: *'I notice my brain is overthinking right now.'* Acknowledging it reduces its emotional grip.\n\n"
            "• **Step 2: The Two-Column Control Filter**\n"
            "  Grab a piece of paper and draw two columns:\n"
            "  - **Column A (In My Direct Control):** My actions, my words, my preparation, my boundaries.\n"
            "  - **Column B (Out of My Control):** Other people's reactions, past decisions, market changes, hypotheticals.\n"
            "  *Action:* Focus 100% of your energy strictly on Column A, and consciously set aside Column B.\n\n"
            "• **Step 3: Shift from 'Why' to 'What is Next'**\n"
            "  Replace open-ended ruminations (*'Why did I say that?'* or *'What if this goes wrong?'*) with a concrete action question: *'What is one small, tangible step I can do in the next 10 minutes?'*\n\n"
            "• **Step 4: Schedule a 10-Minute 'Worry Window'**\n"
            "  Dedicate 4:00 PM–4:10 PM as your worry time. Whenever anxious thoughts pop up outside this slot, tell yourself: *'I have dedicated time to examine this at 4:00 PM.'*\n\n"
            "• **Step 5: Physical Sensory Interruption**\n"
            "  Splash cold water on your face, step outside for fresh air, or stretch your arms overhead for 20 seconds to pull your brain out of the cognitive loop.\n\n"
            "💡 **Key Takeaway:** Action cures overthinking. When in doubt, take the single smallest physical step forward."
        )

    # 7. Sleep, Insomnia & Night Wind-down Questions
    if any(k in msg_lower for k in ["sleep", "insomnia", "cannot sleep", "can't sleep", "falling asleep", "night routine", "wake up tired", "sleep hygiene", "bedtime", "sunday scaries"]):
        return (
            "🌙 **Step-by-Step Guide: Restorative Sleep & Evening Wind-Down Routine**\n\n"
            "High sleep quality is the single highest leverage habit for emotional resilience and mental sharpness.\n\n"
            "• **Step 1: Follow the Science-Backed 10-3-2-1 Protocol**\n"
            "  - **10 hours before bed:** Cut off caffeine (coffee, energy drinks, black tea).\n"
            "  - **3 hours before bed:** Finish heavy dinners and alcohol intake.\n"
            "  - **2 hours before bed:** Conclude intense work tasks and contentious emails.\n"
            "  - **1 hour before bed:** Power down all screens (smartphones, laptops, TVs) to allow natural melatonin production.\n\n"
            "• **Step 2: The Evening 'Brain-Dump' Journal**\n"
            "  Spend 3 minutes jotting down every unfinished task, tomorrow's top 3 priorities, and any nagging thoughts on paper. This signals your subconscious that it's safe to rest.\n\n"
            "• **Step 3: Optimize Sleep Architecture**\n"
            "  Keep your bedroom cool (around 18–20°C / 65–68°F), completely pitch-dark, and well-ventilated.\n\n"
            "• **Step 4: 2-Minute Progressive Body Scan in Bed**\n"
            "  Lie flat on your back. Inhale deeply, tense your feet for 4 seconds, then exhale and release. Move up through calves, thighs, abdomen, chest, shoulders, and jaw until your whole body feels heavy.\n\n"
            "• **Step 5: The 20-Minute Reset Rule**\n"
            "  If you can't fall asleep after 20 minutes, get out of bed, sit in dim light, and read a physical book until you feel drowsy. Keep the bed strictly associated with rest.\n\n"
            "💡 **Key Takeaway:** Consistent sleep and wake times calibrate your circadian clock better than any sleep aid."
        )

    # 8. Workload Stress, Deadlines, Burnout & Boundaries
    if any(k in msg_lower for k in ["workload", "burnout", "deadline", "overwhelm", "too much work", "pressure", "exhausted from work", "swamped", "stress at work", "busy", "exhaustion", "dread"]):
        return (
            "💼 **Step-by-Step Guide: Managing Workload Stress, Deadlines & Setting Boundaries**\n\n"
            "When everything feels urgent, energy fragments quickly. Here is an actionable roadmap to protect your sanity and deliver effectively:\n\n"
            "• **Step 1: The 'Eisenhower & Rule of 1' Triage**\n"
            "  Review your task list and pick the **single highest-impact deliverable** for today. Commit to spending your first 45 focused minutes exclusively on this item before checking emails.\n\n"
            "• **Step 2: Proactive Boundary Communication**\n"
            "  Use this professional script when asked to take on extra urgent tasks:\n"
            "  > *'I'd be happy to help with [Task C]. I am currently dedicated to [Task A] and [Task B] to maintain quality. Which of these should I deprioritize or shift to next week?'*\n\n"
            "• **Step 3: Time-Blocking with Tactical Micro-Breaks**\n"
            "  Work in 50-minute sprints followed by an enforced 5-minute offline break (walk around, hydrate, stretch shoulders). Do not check social media during breaks.\n\n"
            "• **Step 4: Establish a Hard End-of-Day Shutdown Ritual**\n"
            "  At the end of your workday, write tomorrow's 3 primary tasks, close all browser tabs, shut your laptop, and state: *'My workday is complete.'*\n\n"
            "• **Step 5: Protect Your Non-Work Recovery**\n"
            "  Mute work messaging notifications (Slack/Teams/Email) on personal phones during evenings and weekends.\n\n"
            "💡 **Key Takeaway:** Saying 'no' to non-essential tasks is saying 'yes' to high quality and mental sustainability."
        )

    # 9. Workplace Conflict, Difficult Coworkers & Manager Communication
    if any(k in msg_lower for k in ["coworker", "colleague", "manager", "boss", "conflict", "toxic", "argument", "difficult person", "feedback", "criticism", "micromanage"]):
        return (
            "🤝 **Step-by-Step Guide: Navigating Workplace Conflict & Difficult Interpersonal Dynamics**\n\n"
            "Interpersonal friction is one of the biggest drains on workplace mental wellbeing. Here is how to handle it constructively:\n\n"
            "• **Step 1: Enforce the 24-Hour Emotional Buffer**\n"
            "  Never send an immediate email or message when feeling hurt or angry. Draft your raw thoughts in a private offline doc, then review with a clear head the next morning.\n\n"
            "• **Step 2: Use SBI (Situation-Behavior-Impact) Framework**\n"
            "  Structure any feedback or difficult conversation strictly on observable facts rather than accusations:\n"
            "  - **Situation:** *'In yesterday's project review meeting...'* \n"
            "  - **Behavior:** *'...when feedback was shared without advance notice...'* \n"
            "  - **Impact:** *'...it led to confusion regarding our team deliverables. How can we streamline this communication going forward?'*\n\n"
            "• **Step 3: Separate Intent from Impact**\n"
            "  Assume positive or neutral intent until proven otherwise. Most workplace friction stems from misaligned priorities or stress, not personal malice.\n\n"
            "• **Step 4: Keep Professional Documentation & Boundaries**\n"
            "  Summarize verbal agreements via follow-up emails (*'Thanks for aligning today; confirming we agreed on X by Friday'*). Keep discussions focused on tasks and deliverables.\n\n"
            "• **Step 5: Seek HR or Mentorship Escalation If Needed**\n"
            "  If behavior is chronically toxic or hostile, document specific timestamps and consult your HR / EAP team for mediated resolution.\n\n"
            "💡 **Key Takeaway:** You cannot control how others behave, but you have 100% control over how professionally and calmly you respond."
        )

    # 10. Presentation Anxiety, Imposter Syndrome & Meeting Nerves
    if any(k in msg_lower for k in ["presentation", "public speaking", "imposter", "meeting", "nervous before", "not good enough", "confidence", "self-doubt", "speaking", "perfectionism"]):
        return (
            "🎤 **Step-by-Step Guide: Overcoming Presentation Nerves & Imposter Syndrome**\n\n"
            "Nervousness before presenting is physiological excitement. Here is how to channel that adrenaline into commanding confidence:\n\n"
            "• **Step 1: Cognitive Reframe (Nerves ➔ Readiness)**\n"
            "  When your heart speeds up, tell yourself: *'My body is generating energy to help me perform at my best.'* Research shows this reframe drastically improves presentation flow.\n\n"
            "• **Step 2: The 3-Anchor Outline Method**\n"
            "  Never memorize scripts word-for-word. Keep a simple index card with **3 core message bullets**. If you lose your place, glance at your 3 anchors.\n\n"
            "• **Step 3: The Double-Inhale Physiological Sigh (2 Minutes Prior)**\n"
            "  Take two quick inhales through your nose, followed by one long, slow exhale through your mouth. Repeat 3 times. This immediately halts the fight-or-flight reflex.\n\n"
            "• **Step 4: The 5-Second Opening Pause**\n"
            "  When you begin, take a breath, look at your audience/screen, smile, and wait 3 full seconds before speaking. This establishes calm authority.\n\n"
            "• **Step 5: Silence the Imposter Voice**\n"
            "  Remind yourself: *'I am in this room because of my experience and value. I do not have to know everything; I am here to share useful insights.'*\n\n"
            "💡 **Key Takeaway:** Audiences do not want perfection; they want authenticity and clear takeaways."
        )

    # 11. Focus, Procrastination, ADHD & Energy Slump
    if any(k in msg_lower for k in ["focus", "procrastinat", "distract", "concentrat", "pomodoro", "deep work", "motivation", "lazy", "slump", "fog", "tired", "adhd", "paralysis"]):
        return (
            "⚡ **Step-by-Step Guide: Beating Procrastination & Unlocking Deep Focus**\n\n"
            "Procrastination is an emotional regulation hurdle (avoiding perceived friction), not a lack of willpower. Use these tactical steps:\n\n"
            "• **Step 1: The '5-Minute Rule' Kickstart**\n"
            "  Tell yourself you only need to work on the intimidating task for **5 minutes**. Once you overcome the friction of starting, cognitive momentum takes over.\n\n"
            "• **Step 2: Create a Distraction-Free Digital Bubble**\n"
            "  Close all browser tabs except the single tool you need. Place your phone in another room or turn on 'Work Focus' mode.\n\n"
            "• **Step 3: Structure 25/5 Pomodoro Sprints**\n"
            "  Set a timer for 25 minutes of deep, uninterrupted work. When the bell rings, take a 5-minute restorative break (water, standing stretch). Complete 3–4 cycles.\n\n"
            "• **Step 4: Defeat Afternoon Brain Fog (Circadian Dip)**\n"
            "  Between 2:00 PM–3:30 PM, do a 5-minute walk outside in natural sunlight, drink a large glass of cold water with electrolytes, and tackle low-friction administrative tasks.\n\n"
            "• **Step 5: Micro-Reward System**\n"
            "  Pair completing a difficult milestone with an enjoyable reward (favorite tea, listening to a podcast episode, or a relaxing evening walk).\n\n"
            "💡 **Key Takeaway:** Motivation follows action, not the other way around. Lower the barrier to your first minute of work."
        )

    # 12. Desk Ergonomics, Posture, Neck/Back Tension & Eye Strain
    if any(k in msg_lower for k in ["neck", "back pain", "posture", "ergonomic", "eye strain", "sitting", "desk", "stretch", "shoulder", "body pain"]):
        return (
            "🧘 **Step-by-Step Guide: Desk Ergonomics & 5-Minute Tension Relief Routine**\n\n"
            "Physical posture directly influences breathing depth, fatigue, and mental focus. Follow these quick corrections:\n\n"
            "• **Step 1: Ergonomic Desk Alignment**\n"
            "  - **Monitor Height:** Position the top third of your screen at eye level so your neck remains neutral.\n"
            "  - **Seating:** Feet flat on the floor with knees and hips at 90-degree angles.\n"
            "  - **Elbows:** Rest arms at 90 degrees with wrists straight on the desk.\n\n"
            "• **Step 2: 20-20-20 Eye Strain Prevention**\n"
            "  Every 20 minutes, look at an object 20 feet away for 20 seconds. Blink slowly 10 times to rehydrate your eyes.\n\n"
            "• **Step 3: Upper Body & Chest Opener (30 Seconds)**\n"
            "  Interlace your fingers behind your lower back, gently pull your shoulder blades together, and lift your chin slightly while taking 3 deep breaths.\n\n"
            "• **Step 4: Neck & Trapezius Mobility (45 Seconds)**\n"
            "  Gently tilt your right ear to your right shoulder for 15 seconds. Switch to the left side. Finish with 5 gentle chin tucks.\n\n"
            "• **Step 5: Standing Lumbar Reset (30 Seconds)**\n"
            "  Stand up, place your hands on your lower hips, and gently lean back to decompress your lumbar spine after long sitting sessions.\n\n"
            "💡 **Key Takeaway:** Micro-movements every 45 minutes prevent chronic musculoskeletal fatigue and keep oxygen flowing."
        )

    # 13. Work-Life Balance & Setting Healthy Boundaries
    if any(k in msg_lower for k in ["work-life balance", "work life balance", "boundar", "saying no", "working late", "unplug", "disconnect", "personal life"]):
        return (
            "⚖️ **Step-by-Step Guide: Establishing Sustainable Work-Life Balance & Boundaries**\n\n"
            "Sustainable career performance requires non-negotiable rest and clear boundaries between work and personal life:\n\n"
            "• **Step 1: Define Your Non-Negotiable Core Hours**\n"
            "  Establish a consistent start time (e.g., 9:00 AM) and hard cutoff time (e.g., 6:00 PM). Communicate these hours in your email signature and chat status.\n\n"
            "• **Step 2: The Physical Transition Buffer (Decompression Ritual)**\n"
            "  Mark the transition between work and evening with a clear sensory shift: change out of work clothes, go for a 15-minute walk, or listen to music.\n\n"
            "• **Step 3: The Script for Saying 'No' with Grace**\n"
            "  > *'Thank you for thinking of me for this initiative. Given my current commitments to [Primary Project], I won't be able to dedicate the focus it deserves right now.'*\n\n"
            "• **Step 4: Establish Digital Curfews**\n"
            "  Set 'Do Not Disturb' on your phone and work laptop starting 1 hour after work ends. Avoid checking work messages right before bed or first thing in the morning.\n\n"
            "• **Step 5: Protect Weekend Recovery Time**\n"
            "  Dedicate weekends to rejuvenating hobbies, time with loved ones, and physical activities without the background hum of work anxiety.\n\n"
            "💡 **Key Takeaway:** You teach people how to treat your time by how respectfully you guard your own boundaries."
        )

    # 14. Mindfulness, Daily Routine, Gratitude & Mental Fitness
    if any(k in msg_lower for k in ["mindful", "meditat", "gratitude", "self-care", "self care", "routine", "habit", "morning", "mental fitness"]):
        return (
            "🌿 **Step-by-Step Guide: Daily Mindfulness & Mental Fitness Routine**\n\n"
            "Building a calm, resilient mindset is like training a muscle. Here is an easy daily routine to stay centered:\n\n"
            "• **Step 1: The 5-Minute Morning Grounding Anchor**\n"
            "  Before looking at your phone in the morning, drink a tall glass of water, step into natural light, and take 5 slow diaphragmatic breaths.\n\n"
            "• **Step 2: 3-Item Daily Gratitude Practice**\n"
            "  Write down 3 specific things you appreciate today (e.g., a warm cup of coffee, supportive feedback, clear weather). Specificity rewires the brain for optimism.\n\n"
            "• **Step 3: Midday Mindfulness Check-In (60 Seconds)**\n"
            "  At lunch, pause and ask yourself: *'Am I clenching my jaw? How is my breathing? What does my body need right now?'*\n\n"
            "• **Step 4: Mindful Eating / Tea Break**\n"
            "  Spend 5 minutes savoring a meal or warm beverage without staring at a screen — notice the aroma, warmth, and textures.\n\n"
            "• **Step 5: Evening Reflection & Letting Go**\n"
            "  Acknowledge 1 win from today, forgive yourself for any unfinished items, and set the intention to rest.\n\n"
            "💡 **Key Takeaway:** Small, consistent 1-minute mindfulness anchors create lasting emotional balance throughout busy workdays."
        )

    # 15. General "Question" / "How to" / "What is" / "Tips for" / "Why do I" / Step-by-Step Fallback
    is_question = any(msg_lower.startswith(w) for w in ["how", "what", "why", "where", "when", "can you", "could you", "should i", "tell me", "give me", "explain", "ways", "tips", "step"]) or "?" in msg

    if is_question:
        clean_topic = msg.rstrip("?").strip()
        return (
            f"✨ **Step-by-Step Wellness Guide: {clean_topic.capitalize()}**\n\n"
            f"Here is a structured, practical roadmap tailored to address *\"{clean_topic}\"*:\n\n"
            f"• **Step 1: Assess & Identify the Core Need**\n"
            f"  Pause and define your primary objective. Clarify what is directly within your control versus what is external uncertainty.\n\n"
            f"• **Step 2: Break into 10-Minute Micro-Actions**\n"
            f"  Avoid tackling everything at once. Choose the single simplest action step you can complete in the next 10 minutes to generate positive momentum.\n\n"
            f"• **Step 3: Protect Your Physical & Mental Energy**\n"
            f"  Ensure you are hydrated, taking regular screen breaks, and maintaining calm breathing as you work through this.\n\n"
            f"• **Step 4: Apply Cognitive Reframing & Self-Compassion**\n"
            f"  Treat yourself with the same empathy you would offer a respected friend or teammate. Progress is built on small, steady adjustments.\n\n"
            f"• **Step 5: Review, Celebrate & Adjust**\n"
            f"  After taking action, reflect on how you feel and refine your approach for tomorrow.\n\n"
            f"💡 **Key Takeaway:** Every challenge becomes manageable when broken down into clear, sequential micro-steps. Would you like to explore any specific step further?"
        )

    # 16. Emotion Expressions & Empathic Listening
    vader = _get_vader()
    compound = vader.polarity_scores(msg)["compound"] if vader else 0.0

    if compound >= 0.15:
        return (
            f"🌟 **Wonderful to hear! You shared: *\"{msg}\"***\n\n"
            "Acknowledging positive moments reinforces cognitive vitality and resilience. Here is a quick step-by-step to sustain this positive energy:\n\n"
            "• **Step 1:** Take 30 seconds to savor what went well today.\n"
            "• **Step 2:** Channel this momentum into a creative challenge or sharing appreciation with a peer.\n"
            "• **Step 3:** Jot down this highlight in your journal to look back on during challenging days.\n\n"
            "How can I best support your wellness, goals, or questions today?"
        )
    elif compound <= -0.1:
        return (
            f"💙 **I hear you, and thank you for sharing that: *\"{msg}\"***\n\n"
            "It is completely valid to experience tough moments. Here is a gentle 3-step reset to help you through:\n\n"
            "• **Step 1: Physical Grounding** — Take 3 deep, slow breaths and relax your shoulders and jaw.\n"
            "• **Step 2: Self-Compassion** — Remind yourself: *'It is okay to take things one step at a time today.'*\n"
            "• **Step 3: Smallest Next Step** — What is one gentle thing that would bring you comfort or ease right now?\n\n"
            "Would you like a guided breathing exercise, workload pacing tips, or to talk through what happened?"
        )
    else:
        return (
            f"💬 **Thank you for sharing: *\"{msg}\"***\n\n"
            "As your dedicated AI wellness coach, I'm here to provide structured **step-by-step guidance** on:\n\n"
            "• **1. Managing Workplace Stress & Deadlines**\n"
            "• **2. Overcoming Overthinking & Improving Sleep**\n"
            "• **3. Guided Breathing & Calming Resets**\n"
            "• **4. Deep Focus & Desk Ergonomics**\n\n"
            "What specific question or topic would you like to explore step by step?"
        )

def wellness_chat_reply(message: str, history: list[dict] | None = None, coaching_track: str = "General") -> dict:
    """
    Dedicated AI wellness assistant chat handler.
    Completely decoupled from facial emotion AI context to provide a focused,
    responsive, and comprehensive conversation experience for all employee questions.
    Returns reply text, flagged crisis status, dynamic follow-up suggestions, and active track.
    """
    if _contains_crisis_language(message):
        return {
            "reply": CRISIS_MESSAGE,
            "flagged": True,
            "suggestions": [
                "📞 Give me 24/7 confidential crisis helplines",
                "🏢 How to reach company EAP support",
                "🌬️ Guide me through a 2-minute calming breath",
                "💙 I need a gentle grounding moment"
            ],
            "track": coaching_track
        }

    try:
        model, tokenizer = _get_qwen()
        if model is not None and tokenizer is not None:
            import torch
            sys_prompt = (
                f"You are MoodMentor AI ({coaching_track} track), an empathetic, insightful, and supportive workplace wellness coach. "
                "Your role is to answer questions, listen warmly, validate feelings, and provide clear, practical, "
                "STEP-BY-STEP wellness guidance (Step 1, Step 2, Step 3, Step 4, Step 5) with key takeaways. "
                "Cover topics like stress relief, focus, work-life balance, mindfulness, desk ergonomics, sleep hygiene, and workplace relationships. "
                "You are NOT a doctor or therapist: never diagnose conditions or prescribe medications. "
                "Always format answers with clear numbered steps and actionable bullet points."
            )

            messages = [{"role": "system", "content": sys_prompt}]
            for turn in (history or []):
                if turn.get("role") in ("user", "assistant") and turn.get("content"):
                    messages.append({"role": turn["role"], "content": turn["content"]})
            messages.append({"role": "user", "content": message})

            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=380,
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9,
                )
            generated = output_ids[0][inputs["input_ids"].shape[1]:]
            reply = tokenizer.decode(generated, skip_special_tokens=True).strip()
            if reply and len(reply) > 40:
                followups = get_wellness_chat_followups(message, reply, track=coaching_track)
                return {"reply": reply, "flagged": False, "suggestions": followups, "track": coaching_track}
    except Exception:
        pass

    # Intelligent contextual multi-domain knowledge & step-by-step Q&A engine
    reply = _generate_rule_based_wellness_reply(message, history=history, track=coaching_track)
    followups = get_wellness_chat_followups(message, reply, track=coaching_track)
    return {"reply": reply, "flagged": False, "suggestions": followups, "track": coaching_track}