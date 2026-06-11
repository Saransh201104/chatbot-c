"""
Chatbot NLP Engine
Uses NLTK for text preprocessing + TF-IDF intent classification
+ rule-based context management for multi-turn conversations
"""

import json
import re
import math
import random
import string
from collections import defaultdict, deque
from pathlib import Path

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ─── Ensure NLTK data ────────────────────────
for pkg in ['punkt', 'stopwords', 'wordnet', 'punkt_tab']:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

STOP_WORDS = set(stopwords.words('english')) - {'not', 'no', "don't", "can't", "won't"}
lemmatizer = WordNetLemmatizer()


# ─── Knowledge Base ──────────────────────────

KNOWLEDGE_BASE = {
    "greeting": {
        "patterns": [
            "hello", "hi", "hey", "good morning", "good afternoon",
            "good evening", "howdy", "greetings", "what's up", "sup"
        ],
        "responses": [
            "Hello! 👋 I'm your AI assistant. How can I help you today?",
            "Hi there! Great to see you. What can I do for you?",
            "Hey! I'm ready to help. What's on your mind?",
        ],
        "suggestions": ["Tell me about your services", "I need help with an order", "Pricing info"]
    },
    "farewell": {
        "patterns": [
            "bye", "goodbye", "see you", "take care", "later",
            "quit", "exit", "see ya", "thanks bye", "that's all"
        ],
        "responses": [
            "Goodbye! Have a wonderful day! 😊",
            "Take care! Feel free to come back anytime.",
            "See you later! It was a pleasure assisting you. 👋",
        ],
        "suggestions": []
    },
    "thanks": {
        "patterns": [
            "thank you", "thanks", "thank you so much", "appreciate it",
            "many thanks", "cheers", "much appreciated", "thx"
        ],
        "responses": [
            "You're welcome! 😊 Happy to help anytime.",
            "My pleasure! Is there anything else I can assist you with?",
            "Glad I could help! Let me know if you need anything else.",
        ],
        "suggestions": ["Ask another question", "Leave feedback"]
    },
    "help": {
        "patterns": [
            "help", "support", "assist", "i need help", "can you help",
            "what can you do", "capabilities", "features", "how does this work"
        ],
        "responses": [
            "I'm here to help! 🤖 I can assist you with:\n\n• 📦 **Order tracking & returns**\n• 💰 **Pricing & billing**\n• 🔧 **Technical support**\n• 📋 **Account management**\n• ❓ **General FAQs**\n\nWhat do you need help with?",
        ],
        "suggestions": ["Track my order", "Billing question", "Technical issue"]
    },
    "order_status": {
        "patterns": [
            "track order", "order status", "where is my order",
            "order tracking", "shipping status", "when will it arrive",
            "package location", "delivery status", "check order"
        ],
        "responses": [
            "I can help you track your order! 📦 Please provide your **order ID** (e.g., ORD-12345) and I'll look it up right away.",
            "To check your order status, I'll need your **order number**. You can find it in your confirmation email. What's your order ID?",
        ],
        "suggestions": ["My order ID is...", "I didn't receive a confirmation email", "Cancel my order"]
    },
    "pricing": {
        "patterns": [
            "price", "pricing", "cost", "how much", "rate", "fee",
            "charges", "subscription", "plan", "billing", "invoice"
        ],
        "responses": [
            "Here's our pricing overview 💰:\n\n• **Starter** — Free (up to 100 queries/month)\n• **Pro** — $29/month (unlimited queries + priority support)\n• **Enterprise** — Custom pricing (dedicated support + SLA)\n\nWould you like more details on any plan?",
        ],
        "suggestions": ["Tell me about the Pro plan", "Enterprise pricing", "Free trial info"]
    },
    "refund": {
        "patterns": [
            "refund", "return", "money back", "cancel order", "cancellation",
            "get my money back", "return policy", "dispute charge"
        ],
        "responses": [
            "I understand you'd like a refund. 💳 Our policy:\n\n• **7-day** no-questions-asked return window\n• Refunds processed within **3–5 business days**\n• Original payment method credited\n\nShall I initiate a refund request for you?",
        ],
        "suggestions": ["Yes, process my refund", "What's my order number?", "Talk to a human agent"]
    },
    "technical_issue": {
        "patterns": [
            "not working", "broken", "error", "bug", "issue", "problem",
            "crash", "failed", "doesn't work", "can't login", "404", "500"
        ],
        "responses": [
            "I'm sorry you're experiencing issues! 🔧 Let's troubleshoot:\n\n1. **Clear browser cache** and try again\n2. Check your **internet connection**\n3. Try an **incognito/private** window\n4. If the issue persists, describe the error message\n\nWhat specific problem are you seeing?",
        ],
        "suggestions": ["I see an error message", "Can't log in", "Escalate to tech team"]
    },
    "account": {
        "patterns": [
            "account", "profile", "password", "login", "sign in", "sign up",
            "register", "forgot password", "change email", "update profile"
        ],
        "responses": [
            "I can help with account management! 👤\n\n• **Reset password** → Click 'Forgot Password' on the login page\n• **Update profile** → Go to Settings → Profile\n• **Change email** → Settings → Account → Email\n\nWhat would you like to do?",
        ],
        "suggestions": ["Reset my password", "Update my email", "Delete my account"]
    },
    "human_agent": {
        "patterns": [
            "human", "agent", "real person", "speak to someone",
            "live chat", "escalate", "transfer", "representative", "staff"
        ],
        "responses": [
            "I'll connect you with a human agent right away! 👨‍💼\n\nAverage wait time: **2–3 minutes**\n\nAlternatively:\n• 📧 Email: support@company.com\n• 📞 Phone: +1-800-123-4567 (Mon–Fri, 9 AM–6 PM EST)\n\nWould you like me to initiate the live chat?",
        ],
        "suggestions": ["Yes, start live chat", "Send an email instead", "I'll wait"]
    },
    "faq_hours": {
        "patterns": [
            "hours", "open", "available", "working hours", "business hours",
            "when are you open", "support hours", "office hours"
        ],
        "responses": [
            "Our support hours are:\n\n🕘 **Monday – Friday**: 9 AM – 6 PM EST\n🕘 **Saturday**: 10 AM – 4 PM EST\n❌ **Sunday**: Closed\n\nThis AI chatbot is available **24/7**! Is there anything I can help you with right now?",
        ],
        "suggestions": ["Talk to a human agent", "Send a support ticket", "Something else"]
    },
    "fallback": {
        "patterns": [],
        "responses": [
            "I'm not quite sure I understood that. 🤔 Could you rephrase or choose from the options below?",
            "Hmm, that's a tricky one! Let me suggest some options that might help:",
            "I didn't catch that. Here are some things I can help with:",
        ],
        "suggestions": ["Order support", "Billing help", "Technical issue", "Talk to a human"]
    }
}


# ─── TF-IDF Classifier ───────────────────────

class TFIDFClassifier:
    def __init__(self, knowledge_base):
        self.kb = knowledge_base
        self.vocab = {}
        self.idf = {}
        self.intent_vectors = {}
        self._build_index()

    def _tokenize(self, text):
        tokens = word_tokenize(text.lower())
        tokens = [lemmatizer.lemmatize(t) for t in tokens
                  if t not in string.punctuation and t not in STOP_WORDS and len(t) > 1]
        return tokens

    def _build_index(self):
        # Collect all documents per intent
        intent_docs = {}
        all_tokens = []
        for intent, data in self.kb.items():
            if intent == 'fallback':
                continue
            tokens = []
            for p in data['patterns']:
                t = self._tokenize(p)
                tokens.extend(t)
                all_tokens.extend(t)
            intent_docs[intent] = tokens

        # Build vocabulary
        vocab_set = set(all_tokens)
        self.vocab = {w: i for i, w in enumerate(vocab_set)}
        N = len(intent_docs)

        # IDF
        doc_freq = defaultdict(int)
        for tokens in intent_docs.values():
            for w in set(tokens):
                doc_freq[w] += 1
        self.idf = {w: math.log((N + 1) / (df + 1)) + 1
                    for w, df in doc_freq.items()}

        # TF-IDF vectors per intent
        for intent, tokens in intent_docs.items():
            tf = defaultdict(int)
            for t in tokens:
                tf[t] += 1
            total = len(tokens) or 1
            vec = {}
            for w, cnt in tf.items():
                vec[w] = (cnt / total) * self.idf.get(w, 1)
            # Normalize
            norm = math.sqrt(sum(v ** 2 for v in vec.values())) or 1
            self.intent_vectors[intent] = {w: v / norm for w, v in vec.items()}

    def classify(self, text):
        tokens = self._tokenize(text)
        if not tokens:
            return 'fallback', 0.0

        # Query TF-IDF
        tf = defaultdict(int)
        for t in tokens:
            tf[t] += 1
        total = len(tokens)
        query_vec = {}
        for w, cnt in tf.items():
            query_vec[w] = (cnt / total) * self.idf.get(w, 1)
        norm = math.sqrt(sum(v ** 2 for v in query_vec.values())) or 1
        query_vec = {w: v / norm for w, v in query_vec.items()}

        # Cosine similarity
        scores = {}
        for intent, ivec in self.intent_vectors.items():
            common = set(query_vec) & set(ivec)
            scores[intent] = sum(query_vec[w] * ivec[w] for w in common)

        if not scores or max(scores.values()) < 0.05:
            return 'fallback', 0.0

        best = max(scores, key=scores.get)
        return best, round(min(scores[best] * 2, 1.0), 3)


# ─── Context Manager ─────────────────────────

class ContextManager:
    """Keeps short-term memory per session (last 5 turns)."""
    def __init__(self, window=5):
        self.sessions = defaultdict(lambda: deque(maxlen=window))

    def add(self, session_id, intent, user_msg):
        self.sessions[session_id].append({'intent': intent, 'msg': user_msg})

    def last_intent(self, session_id):
        hist = self.sessions[session_id]
        if len(hist) >= 2:
            return hist[-2]['intent']
        return None

    def get_history(self, session_id):
        return list(self.sessions[session_id])


# ─── Main Engine ─────────────────────────────

class ChatbotEngine:
    def __init__(self):
        self.kb = KNOWLEDGE_BASE
        self.classifier = TFIDFClassifier(self.kb)
        self.context = ContextManager()

    def _preprocess(self, text):
        text = text.strip().lower()
        text = re.sub(r'[^\w\s\']', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text

    def respond(self, user_message, session_id='default'):
        clean = self._preprocess(user_message)
        intent, confidence = self.classifier.classify(clean)

        # Context boosting: if follow-up on same topic, raise confidence
        last = self.context.last_intent(session_id)
        if last and last == intent:
            confidence = min(confidence + 0.1, 1.0)

        # Keyword overrides for critical intents
        kw_map = {
            r'\brefund|return|money back\b': 'refund',
            r'\bhuman|agent|real person\b':  'human_agent',
            r'\border.*(status|track|where)\b': 'order_status',
        }
        for pattern, forced_intent in kw_map.items():
            if re.search(pattern, clean, re.I):
                intent = forced_intent
                confidence = max(confidence, 0.85)
                break

        data = self.kb.get(intent, self.kb['fallback'])
        response = random.choice(data['responses'])
        suggestions = data.get('suggestions', [])

        self.context.add(session_id, intent, user_message)

        return {
            'response':    response,
            'intent':      intent,
            'confidence':  confidence,
            'suggestions': suggestions
        }
