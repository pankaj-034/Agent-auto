# -*- coding: utf-8 -*-
"""
AutoStream Conversational AI Agent
====================================
Company: ServiceHive | Product: Inflx  Social-to-Lead Agentic Workflow

Built with:
  - LangGraph (state machine / agentic workflow)
  - Gemini 2.0 Flash (LLM)
  - RAG from local knowledge_base.md
  - Persistent Lead Capture (leads.json)
"""
import sys
import io
import os
import re
import json
from typing import Annotated, TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────────────────────
# 1. KNOWLEDGE BASE  (cached RAG)
# ─────────────────────────────────────────────────────────────

_KB_CACHE: str = ""

def get_kb_context() -> str:
    """Read knowledge_base.md once; cache in memory for speed."""
    global _KB_CACHE
    if _KB_CACHE:
        return _KB_CACHE
    kb_path = os.path.join(os.path.dirname(__file__), "knowledge_base.md")
    if os.path.exists(kb_path):
        with open(kb_path, "r", encoding="utf-8") as f:
            _KB_CACHE = f.read()
    else:
        _KB_CACHE = "No knowledge base found."
    return _KB_CACHE


# ─────────────────────────────────────────────────────────────
# 2. LEAD PERSISTENCE
# ─────────────────────────────────────────────────────────────

LEADS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leads.json")


def _load_leads_db() -> dict:
    if os.path.exists(LEADS_FILE):
        with open(LEADS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"total_sessions": 0, "leads_captured": 0, "leads": []}


def _save_leads_db(db: dict):
    with open(LEADS_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)


def increment_session():
    db = _load_leads_db()
    db["total_sessions"] += 1
    _save_leads_db(db)


def save_lead(name: str, email: str, platform: str) -> str:
    """Persist a lead and print a confirmation banner."""
    from datetime import datetime
    db = _load_leads_db()
    db["leads_captured"] += 1
    db["leads"].append({
        "id":           db["leads_captured"],
        "name":         name,
        "email":        email,
        "platform":     platform,
        "captured_at":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    _save_leads_db(db)

    print("")
    print("=" * 55)
    print("  [LEAD CAPTURED]")
    print(f"  Name    : {name}")
    print(f"  Email   : {email}")
    print(f"  Platform: {platform}")
    print(f"  Total leads: {db['leads_captured']}")
    print("=" * 55)
    print("")
    return f"Lead saved: {name} / {email} / {platform}"


# ─────────────────────────────────────────────────────────────
# 3. AGENT STATE
# ─────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages:   List[BaseMessage]   # full conversation history
    intent:     str                 # latest classified intent
    lead_info:  Dict[str, str]      # {name, email, platform}
    next_step:  str                 # routing signal between turns


# ─────────────────────────────────────────────────────────────
# 4. LLM  (Gemini with MockLLM fallback)
# ─────────────────────────────────────────────────────────────

class MockLLM:
    """Instant offline LLM — used when Gemini is unavailable."""

    def invoke(self, prompt: str):
        p = prompt.lower()

        # Intent classification
        if "classify" in p:
            user = p.split("user input:")[-1] if "user input:" in p else p
            high   = ["sign up", "join", "try", "pro plan", "buy", "get started", "subscribe"]
            price  = ["price", "cost", "plan", "pricing", "how much", "feature"]
            greet  = ["hi", "hello", "hey", "good morning", "good evening"]
            if any(k in user for k in high):
                return AIMessage(content="High-intent lead")
            if any(k in user for k in price):
                return AIMessage(content="Product or pricing inquiry")
            if any(k in user for k in greet):
                return AIMessage(content="Casual greeting")
            return AIMessage(content="Other")

        # RAG answer
        if "knowledge base" in p:
            return AIMessage(content=(
                "AutoStream offers two plans:\n"
                "* Basic Plan - $29/month: 10 videos/month, 720p resolution.\n"
                "* Pro Plan   - $79/month: Unlimited videos, 4K resolution, "
                "AI captions, and 24/7 Priority Support.\n\n"
                "Refund Policy: No refunds after 7 days."
            ))

        # General response
        return AIMessage(content=(
            "Hi! I'm the AutoStream AI assistant. "
            "I can help with pricing, features, and sign-up. "
            "What would you like to know?"
        ))


# Network / quota error keywords
_NET_ERRORS = ("429", "quota", "rate", "read error", "connection",
               "10054", "10053", "timeout", "remotedisconnected",
               "eoferror", "broken pipe", "winerror")


class FallbackLLM:
    """Wraps Gemini; falls back to MockLLM on quota or network errors."""

    def __init__(self, real_llm, mock_llm):
        self.real     = real_llm
        self.mock     = mock_llm
        self._use_mock = False
        self._fails    = 0

    def invoke(self, prompt: str):
        if self._use_mock:
            return self.mock.invoke(prompt)
        try:
            result = self.real.invoke(prompt)
            self._fails = 0
            return result
        except Exception as exc:
            err = str(exc).lower()
            if any(k in err for k in _NET_ERRORS):
                self._fails += 1
                if self._fails >= 2:
                    print("\n[WARNING] Switching to MockLLM permanently.")
                    self._use_mock = True
                else:
                    print(f"\n[WARNING] Network error #{self._fails} — using MockLLM this turn.")
                return self.mock.invoke(prompt)
            raise


# Initialise LLM
_api_key = os.getenv("GOOGLE_API_KEY")
if _api_key:
    _real = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0, google_api_key=_api_key)
    llm   = FallbackLLM(_real, MockLLM())
    print("[INFO] Gemini 2.0 Flash ready (MockLLM fallback enabled).")
else:
    print("[WARNING] GOOGLE_API_KEY not set — using MockLLM.")
    llm = MockLLM()


# ─────────────────────────────────────────────────────────────
# 5. FAST LOCAL FIELD EXTRACTION  (no API call)
# ─────────────────────────────────────────────────────────────

# Words that must never be mistaken for a person's name
_NON_NAMES = {
    "pro", "plan", "basic", "sign", "up", "join", "subscribe", "try",
    "start", "get", "started", "hi", "hey", "hello", "yes", "no",
    "autostream", "ok", "okay", "sure", "please", "help", "quite",
    "quit", "exit", "buy", "pricing", "price", "features", "feature",
    "want", "would", "like", "need", "information", "info",
}

_PLATFORMS = ["youtube", "instagram", "tiktok", "twitter", "facebook", "linkedin"]


def extract_fields(text: str, current: Dict[str, str]) -> Dict[str, str]:
    """
    Extract name / email / platform from user text using regex only.
    Never overwrites a field that is already filled.
    """
    info = dict(current)
    t    = text.strip()

    # Email — instant regex
    if not info["email"]:
        m = re.search(r"[\w.+\-]+@[\w\-]+\.[a-zA-Z]{2,}", t)
        if m:
            info["email"] = m.group().lower()

    # Platform — keyword scan
    if not info["platform"]:
        for plat in _PLATFORMS:
            if plat in t.lower():
                info["platform"] = plat.capitalize()
                break

    # Name — phrase pattern first, then bare-word heuristic
    if not info["name"]:
        m = re.search(
            r"(?:my name is|i(?:'| a)?m|name\s*[:\-]?)\s*([A-Za-z]+(?:\s+[A-Za-z]+)?)",
            t, re.IGNORECASE
        )
        if m:
            candidate = m.group(1).strip().title()
            if candidate.lower() not in _NON_NAMES:
                info["name"] = candidate
        else:
            # Bare word(s) — only accept if no blacklisted word
            if re.match(r"^[A-Za-z]+(?:\s+[A-Za-z]+)?$", t):
                words = set(t.lower().split())
                if not (words & _NON_NAMES):
                    info["name"] = t.strip().title()

    return info


# ─────────────────────────────────────────────────────────────
# 6. GRAPH NODES
# ─────────────────────────────────────────────────────────────

def intent_classifier_node(state: AgentState) -> dict:
    """Classify the user's latest message."""
    last_msg = state["messages"][-1].content
    prompt = (
        'Classify the user\'s intent into EXACTLY one of:\n'
        '1. "Casual greeting"\n'
        '2. "Product or pricing inquiry"\n'
        '3. "High-intent lead"  (wants to sign up / try / subscribe / join a plan)\n'
        '4. "Other"\n\n'
        f'User Input: "{last_msg}"\n\n'
        'Respond with ONLY the category name — no extra text.'
    )
    response = llm.invoke(prompt)
    intent   = response.content.strip()
    print(f"  [INTENT] -> {intent}")
    return {"intent": intent}


def router_node(state: AgentState) -> str:
    """
    Route to the correct node.
    Stays in lead_capture if:
      - next_step == 'lead_capture'  (flow already started, even if lead_info empty)
      - or any lead_info field has been filled
    """
    intent    = state.get("intent", "")
    lead_info = state.get("lead_info", {})
    next_step = state.get("next_step", "")

    if next_step == "lead_capture" or any(lead_info.values()):
        return "lead_capture"
    if "high-intent lead" in intent.lower():
        return "lead_capture"
    if "product or pricing" in intent.lower():
        return "retrieve_rag"
    return "general_response"


def retrieve_rag_node(state: AgentState) -> dict:
    """Answer pricing / product questions using the knowledge base."""
    context = get_kb_context()
    query   = state["messages"][-1].content
    prompt  = (
        "You are a helpful AI assistant for AutoStream, a SaaS video editing platform.\n"
        "Use ONLY the knowledge base below to answer the user's question.\n"
        "If the answer is not in the knowledge base, say so politely.\n\n"
        f"--- Knowledge Base ---\n{context}\n--- End ---\n\n"
        f"Question: {query}\n\nAnswer:"
    )
    response = llm.invoke(prompt)
    return {"messages": state["messages"] + [AIMessage(content=response.content)]}


def lead_capture_node(state: AgentState) -> dict:
    """
    Collect name → email → platform ONE AT A TIME.

    Key rules:
    - If this is the very first entry (all fields empty + next_step not yet
      'lead_capture'), the user's message is a trigger phrase like "pro plan"
      — skip extraction, just greet and ask for name.
    - On every subsequent turn, run local fast extraction.
    - Set next_step='lead_capture' while collecting so the router always
      returns here even if the LLM classifies the reply as "Other".
    - Set next_step='END' only when all three fields are filled and saved.
    """
    last_msg  = state["messages"][-1].content
    lead_info = dict(state.get("lead_info", {"name": "", "email": "", "platform": ""}))
    prev_step = state.get("next_step", "")

    # is_first_entry = we just arrived here for the first time (no info, no prior signal)
    is_first_entry = (prev_step != "lead_capture") and not any(lead_info.values())

    if not is_first_entry:
        lead_info = extract_fields(last_msg, lead_info)

    # ── All three collected → save and confirm ────────────────────────────
    if lead_info["name"] and lead_info["email"] and lead_info["platform"]:
        save_lead(lead_info["name"], lead_info["email"], lead_info["platform"])
        reply = (
            "Perfect! Here's what I've captured:\n"
            f"  Name     : {lead_info['name']}\n"
            f"  Email    : {lead_info['email']}\n"
            f"  Platform : {lead_info['platform']}\n\n"
            "You're all set! Our team will reach out to you shortly.\n"
            "Welcome to AutoStream Pro!"
        )
        return {
            "messages":  state["messages"] + [AIMessage(content=reply)],
            "lead_info": lead_info,
            "next_step": "END",
        }

    # ── Ask the next missing field — strictly one at a time ───────────────
    if not lead_info["name"]:
        if is_first_entry:
            reply = (
                "Great choice! Let's get you set up with AutoStream Pro.\n\n"
                "First, what's your full name?"
            )
        else:
            reply = "What's your full name?"

    elif not lead_info["email"]:
        reply = (
            f"Nice to meet you, {lead_info['name']}!\n"
            "What's your email address?"
        )

    else:  # platform missing
        reply = (
            "Almost done! Which creator platform do you mainly use?\n"
            "(e.g. YouTube, Instagram, TikTok, Twitter, Facebook, LinkedIn)"
        )

    return {
        "messages":  state["messages"] + [AIMessage(content=reply)],
        "lead_info": lead_info,
        "next_step": "lead_capture",   # <-- keeps the router here next turn
    }


def general_response_node(state: AgentState) -> dict:
    """Handle greetings and other general conversation."""
    query  = state["messages"][-1].content
    prompt = (
        "You are a warm and professional AI assistant for AutoStream, "
        "an AI-powered video editing SaaS for content creators. "
        f"Respond naturally and helpfully to: {query}"
    )
    response = llm.invoke(prompt)
    return {"messages": state["messages"] + [AIMessage(content=response.content)]}


# ─────────────────────────────────────────────────────────────
# 7. BUILD LANGGRAPH
# ─────────────────────────────────────────────────────────────

workflow = StateGraph(AgentState)
workflow.add_node("classify",         intent_classifier_node)
workflow.add_node("retrieve_rag",     retrieve_rag_node)
workflow.add_node("lead_capture",     lead_capture_node)
workflow.add_node("general_response", general_response_node)

workflow.set_entry_point("classify")

workflow.add_conditional_edges(
    "classify",
    router_node,
    {
        "retrieve_rag":     "retrieve_rag",
        "lead_capture":     "lead_capture",
        "general_response": "general_response",
    },
)

workflow.add_edge("retrieve_rag",     END)
workflow.add_edge("lead_capture",     END)
workflow.add_edge("general_response", END)

app = workflow.compile()


# ─────────────────────────────────────────────────────────────
# 8. INTERACTIVE CLI
# ─────────────────────────────────────────────────────────────

def run_agent():
    increment_session()
    db = _load_leads_db()

    print("")
    print("=" * 55)
    print("  AutoStream AI Agent -- Powered by LangGraph")
    print("  ServiceHive | Inflx Assignment")
    print("=" * 55)
    print(f"  Sessions so far : {db['total_sessions']}")
    print(f"  Leads captured  : {db['leads_captured']}")
    print("  Type 'exit' to stop  |  Type 'leads' for dashboard")
    print("")

    # Persistent conversation state across turns
    state: AgentState = {
        "messages":  [],
        "intent":    "",
        "lead_info": {"name": "", "email": "", "platform": ""},
        "next_step": "",
    }

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("\nAgent: Thanks for chatting! Have a great day.")
            break
        if user_input.lower() == "leads":
            import subprocess
            subprocess.run([sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "view_leads.py")])
            continue

        state["messages"].append(HumanMessage(content=user_input))

        output = app.invoke({
            "messages":  state["messages"],
            "intent":    state["intent"],
            "lead_info": state["lead_info"],
            "next_step": state["next_step"],
        })

        # Merge state — never clear fields that were already collected
        state["messages"] = output["messages"]
        state["intent"]   = output.get("intent", state["intent"])

        merged = dict(state["lead_info"])
        for k, v in output.get("lead_info", {}).items():
            if v:
                merged[k] = v
        state["lead_info"] = merged

        # next_step: prefer output value; keep old value if output didn't set one
        state["next_step"] = output.get("next_step") or state["next_step"]

        print(f"\nAgent: {output['messages'][-1].content}\n")

        if state["next_step"] == "END":
            print("  [Session complete — Lead fully captured!]")
            break


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    run_agent()
