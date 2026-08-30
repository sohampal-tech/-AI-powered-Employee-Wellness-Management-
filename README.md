---
title: Employee Wellness Management Analytics
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: streamlit
sdk_version: 1.42.0
app_file: app.py
pinned: false
license: mit
---

# 🧠 AI-Powered Employee Wellness Management & Analytics Platform

An intelligent, full-stack employee wellness and mental health tracking platform featuring AI-powered emotion and sentiment analytics, real-time facial emotion recognition, conversational wellness coaching, and role-based administrative dashboards.

---

## 🌟 Key Features

- **Multi-Modal Emotion & Sentiment Analysis**:
  - Fine-tuned BERT GoEmotions model for 28-category emotion mapping.
  - Multilingual sentiment intensity analysis powered by VADER & Deep-Translator.
  - Text normalization, lemmatization, and multi-language support (English, Hindi, Bengali, Telugu, Tamil, Marathi, and more).
- **Facial Emotion Recognition**:
  - Real-time deep learning facial feature analysis via RetinaFace & DeepFace.
- **AI Wellness Companion & Coach**:
  - Context-aware coaching suggestions, personalized affirmations, and mood trajectory tracking.
- **Role-Based Access & Analytics**:
  - **Employee Portal**: Personal mood log calendar, interactive analytics, journal tracking, and self-care coaching.
  - **Admin / HR Portal**: Aggregated organizational wellness metrics, department-level mood heatmaps, and sentiment alerts.
- **Secure Authentication**:
  - JWT token-based authentication with bcrypt password hashing and OTP-based email verification.

---

## 🛠️ Tech Stack

- **Frontend / Framework**: Streamlit (Python)
- **NLP & AI Models**: Hugging Face Transformers (`Qwen/Qwen2.5-0.5B-Instruct`, `bhadresh-savani/bert-base-go-emotion`), SpaCy, VADER, DeepFace
- **Database**: PostgreSQL (Neon / Supabase / AWS RDS compatible)
- **Deployment**: Hugging Face Spaces / Streamlit Cloud

---

## ⚙️ Environment Variables & Secrets

To run the application, configure the following secrets in your Space (**Settings -> Variables and secrets**):

| Secret Key | Description | Required |
| :--- | :--- | :---: |
| `DB_HOST` | PostgreSQL Host endpoint | **Yes** |
| `DB_NAME` | PostgreSQL Database name | **Yes** |
| `DB_USER` | PostgreSQL Username | **Yes** |
| `DB_PASSWORD` | PostgreSQL User password | **Yes** |
| `DB_PORT` | PostgreSQL Port (default: `5432`) | No |
| `SECRET_KEY` | JWT Secret string for session tokens | No (auto-fallback) |
| `SMTP_EMAIL` | SMTP sender email for OTPs | Optional |
| `SMTP_APP_PASSWORD` | SMTP application password | Optional |
| `SMTP_HOST` | SMTP server host (e.g. `smtp.gmail.com`) | Optional |
| `SMTP_PORT` | SMTP server port (default: `587`) | Optional |
| `BACKEND_URL` | Optional backend FastAPI service URL | Optional |

---

## 🚀 Local Development

1. **Clone the repository**:
   ```bash
   git clone https://huggingface.co/spaces/soham-cse/employee-wellness-management-analytics
   cd employee-wellness-management-analytics
   ```

2. **Set up Virtual Environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Create a `.env` file with your PostgreSQL credentials.

4. **Launch Application**:
   ```bash
   streamlit run app.py
   ```
