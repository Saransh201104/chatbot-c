# 🤖 NexusAI — AI-Powered Chatbot
### Internship Project | NLP Customer Support Bot

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![NLTK](https://img.shields.io/badge/NLTK-3.8-orange)
![SQLite](https://img.shields.io/badge/SQLite-3-lightgrey)

---

## 📌 Overview

NexusAI is a production-ready AI chatbot for customer support and FAQs.
It uses a custom **TF-IDF intent classifier** built on NLTK, a **context-aware
conversation engine**, and a **Flask REST API** — all backed by **SQLite** for
persistent interaction logging.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        Browser UI                            │
│          (chat window · analytics sidebar · feedback)        │
└────────────────────────┬─────────────────────────────────────┘
                         │ HTTP / REST
┌────────────────────────▼─────────────────────────────────────┐
│                   Flask Application (app.py)                 │
│   /api/chat  /api/session  /api/stats  /api/feedback         │
└────────────────────────┬─────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│              NLP Engine (chatbot_engine.py)                  │
│   NLTK tokenize → lemmatize → TF-IDF classify → respond     │
│   ContextManager (per-session short-term memory)             │
└────────────────────────┬─────────────────────────────────────┘
                         │
┌────────────────────────▼─────────────────────────────────────┐
│                   SQLite Database                            │
│   conversations · sessions · feedback                        │
└──────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

```bash
# 1. Clone / unzip the project
cd ai_chatbot

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Run the test suite (optional but recommended)
python test_chatbot.py

# 4. Start the server
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 🧠 NLP Pipeline

| Step | Tool | Details |
|------|------|---------|
| Tokenization | NLTK `word_tokenize` | Splits text into tokens |
| Stopword removal | NLTK `stopwords` | Removes noise words (keeps negations) |
| Lemmatization | NLTK `WordNetLemmatizer` | Normalises word forms |
| Intent scoring | Custom **TF-IDF** | Cosine similarity across intent vectors |
| Context boost | `ContextManager` | Raises confidence for repeated intent |
| Keyword override | regex guards | Hard rules for critical intents |

---

## 📡 REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/session` | Create a new chat session |
| POST | `/api/chat` | Send a message, get a response |
| POST | `/api/feedback` | Submit thumbs up/down rating |
| GET  | `/api/history/<session_id>` | Full conversation log |
| GET  | `/api/stats` | Aggregate analytics |

---

## 🗄️ Database Schema

```sql
conversations (id, session_id, user_message, bot_response,
               intent, confidence, response_time, timestamp)

sessions      (id, created_at, last_active, message_count)

feedback      (id, conversation_id, rating, timestamp)
```

---

## 📁 Project Structure

```
ai_chatbot/
├── app.py              # Flask server + routes
├── chatbot_engine.py   # NLP engine (TF-IDF + context)
├── test_chatbot.py     # Test suite (8 cases, 100% pass)
├── requirements.txt    # Python dependencies
├── chatbot.db          # SQLite database (auto-created)
└── templates/
    └── index.html      # Chat UI + analytics dashboard
```

---

## 🎓 Internship Notes

- **Technologies used:** Python, NLTK, Flask, SQLite
- **NLP approach:** TF-IDF cosine similarity (no GPU needed, fast inference)
- **Extensibility:** Swap `TFIDFClassifier` with a Hugging Face transformer
  (e.g. `distilbert-base-uncased` fine-tuned on intents) for higher accuracy
- **Test coverage:** 8/8 intents verified in `test_chatbot.py`
- **Logging:** Every interaction is stored in SQLite with timing data

---

*Built as part of an AI/ML internship project.*
