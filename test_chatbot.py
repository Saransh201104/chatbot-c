"""
test_chatbot.py — Quick smoke test for the NLP engine
Run: python test_chatbot.py
"""
import sys
sys.path.insert(0, '.')
from chatbot_engine import ChatbotEngine

bot = ChatbotEngine()
tests = [
    ("hello there",              "greeting"),
    ("track my order please",    "order_status"),
    ("what are your prices?",    "pricing"),
    ("i need a refund",          "refund"),
    ("app is broken",            "technical_issue"),
    ("speak to a human agent",   "human_agent"),
    ("bye goodbye",              "farewell"),
    ("xxxxasdf random text xyz", "fallback"),
]

print("=" * 60)
print("  AI Chatbot NLP Engine — Test Suite")
print("=" * 60)
passed = 0
for msg, expected in tests:
    result = bot.respond(msg, session_id="test")
    intent = result['intent']
    conf   = result['confidence']
    ok = "✅" if intent == expected else "❌"
    if intent == expected:
        passed += 1
    print(f"{ok}  [{msg[:30]:<30}]  intent={intent:<18}  conf={conf:.2f}")

print("=" * 60)
print(f"  Results: {passed}/{len(tests)} passed")
print("=" * 60)
