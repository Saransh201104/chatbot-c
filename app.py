"""
AI-Powered Chatbot - Flask Application
Internship Project | NLP-based Customer Support Bot
"""

from flask import Flask, request, jsonify, render_template, g
import sqlite3
import json
import time
import uuid
from datetime import datetime
from chatbot_engine import ChatbotEngine

app = Flask(__name__)
app.config['DATABASE'] = 'chatbot.db'
app.config['SECRET_KEY'] = 'internship-chatbot-2024'

# ──────────────────────────────────────────────
# DATABASE
# ──────────────────────────────────────────────

def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(app.config['DATABASE'])
        db.row_factory = sqlite3.Row
    return db

@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()

def init_db():
    with app.app_context():
        db = get_db()
        db.executescript('''
            CREATE TABLE IF NOT EXISTS conversations (
                id          TEXT PRIMARY KEY,
                session_id  TEXT NOT NULL,
                user_message TEXT NOT NULL,
                bot_response TEXT NOT NULL,
                intent       TEXT,
                confidence   REAL,
                response_time REAL,
                timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id          TEXT PRIMARY KEY,
                created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
                last_active DATETIME DEFAULT CURRENT_TIMESTAMP,
                message_count INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT,
                rating       INTEGER,
                timestamp    DATETIME DEFAULT CURRENT_TIMESTAMP
            );
        ''')
        db.commit()

# ──────────────────────────────────────────────
# CHATBOT ENGINE
# ──────────────────────────────────────────────

chatbot = ChatbotEngine()

# ──────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/session', methods=['POST'])
def create_session():
    session_id = str(uuid.uuid4())
    db = get_db()
    db.execute('INSERT INTO sessions (id) VALUES (?)', (session_id,))
    db.commit()
    return jsonify({'session_id': session_id})

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_message = data.get('message', '').strip()
    session_id   = data.get('session_id', 'anonymous')

    if not user_message:
        return jsonify({'error': 'Empty message'}), 400

    # Run NLP pipeline
    start = time.time()
    result = chatbot.respond(user_message, session_id)
    elapsed = round(time.time() - start, 3)

    # Persist interaction
    conv_id = str(uuid.uuid4())
    db = get_db()
    db.execute(
        '''INSERT INTO conversations
           (id, session_id, user_message, bot_response, intent, confidence, response_time)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (conv_id, session_id, user_message,
         result['response'], result['intent'],
         result['confidence'], elapsed)
    )
    db.execute(
        '''UPDATE sessions
           SET last_active = CURRENT_TIMESTAMP,
               message_count = message_count + 1
           WHERE id = ?''',
        (session_id,)
    )
    db.commit()

    return jsonify({
        'response':      result['response'],
        'intent':        result['intent'],
        'confidence':    result['confidence'],
        'suggestions':   result.get('suggestions', []),
        'response_time': elapsed,
        'conv_id':       conv_id
    })

@app.route('/api/feedback', methods=['POST'])
def feedback():
    data = request.get_json()
    db = get_db()
    db.execute(
        'INSERT INTO feedback (conversation_id, rating) VALUES (?, ?)',
        (data.get('conv_id'), data.get('rating'))
    )
    db.commit()
    return jsonify({'status': 'ok'})

@app.route('/api/history/<session_id>')
def history(session_id):
    db = get_db()
    rows = db.execute(
        '''SELECT user_message, bot_response, intent, confidence, timestamp
           FROM conversations WHERE session_id = ?
           ORDER BY timestamp ASC''',
        (session_id,)
    ).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route('/api/stats')
def stats():
    db = get_db()
    total  = db.execute('SELECT COUNT(*) FROM conversations').fetchone()[0]
    today  = db.execute(
        "SELECT COUNT(*) FROM conversations WHERE DATE(timestamp)=DATE('now')"
    ).fetchone()[0]
    avg_rt = db.execute('SELECT AVG(response_time) FROM conversations').fetchone()[0]
    top    = db.execute(
        '''SELECT intent, COUNT(*) c FROM conversations
           GROUP BY intent ORDER BY c DESC LIMIT 5'''
    ).fetchall()
    sessions_total = db.execute('SELECT COUNT(*) FROM sessions').fetchone()[0]
    avg_rating = db.execute('SELECT AVG(rating) FROM feedback').fetchone()[0]

    return jsonify({
        'total_messages':  total,
        'messages_today':  today,
        'avg_response_ms': round((avg_rt or 0) * 1000, 1),
        'top_intents':     [dict(r) for r in top],
        'total_sessions':  sessions_total,
        'avg_rating':      round(avg_rating or 0, 1)
    })

# ──────────────────────────────────────────────

if __name__ == '__main__':
    init_db()
    print("🤖  AI Chatbot running at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
