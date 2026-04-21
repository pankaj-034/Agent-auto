# -*- coding: utf-8 -*-
"""
AutoStream Conversational AI Agent
====================================
Company: ServiceHive | Product: Inflx
Assignment: Social-to-Lead Agentic Workflow

Built with:
  - LangGraph (state machine / agentic workflow)
  - Gemini 1.5 Flash (LLM)
  - RAG from local knowledge_base.md
  - Mock Lead Capture Tool
"""
import sys, io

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
# 1. KNOWLEDGE BASE (RAG)
# ─────────────────────────────────────────────────────────────

def get_kb_context() -> str:
    """Reads the local knowledge base file for RAG retrieval."""
    kb_path = os.path.join(os.path.dirname(__file__), "knowledge_base.md")
    if os.path.exists(kb_path):
        with open(kb_path, "r", encoding="utf-8") as f:
            return f.read()
    return "No knowledge base found."


# ─────────────────────────────────────────────────────────────
# 2. LEAD PERSISTENCE + MOCK LEAD CAPTURE TOOL
# ─────────────────────────────────────────────────────────────

LEADS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leads.json")

def _load_leads_db() -> dict:
    """Load the leads database from disk."""
    if os.path.exists(LEADS_FILE):
        with open(LEADS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"total_sessions": 0, "leads_captured": 0, "leads": []}

def _save_leads_db(db: dict):
    """Persist the leads database to disk."""
    with open(LEADS_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)

def increment_session():
    """Call at the start of every new agent session to track total interactions."""
    db = _load_leads_db()
    db["total_sessions"] += 1
    _save_leads_db(db)

def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Tool is called ONLY after all three lead fields are collected.
    Saves the lead to leads.json AND prints confirmation.
    """
    from datetime import datetime

    # --- Save to persistent storage ---
    db = _load_leads_db()
    db["leads_captured"] += 1
    db["leads"].append({
        "id":        db["leads_captured"],
        "name":      name,
        "email":     email,
        "platform":  platform,
        "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    _save_leads_db(db)

    print("")
    print("=" * 55)
    print("  [TOOL EXECUTION] Lead Captured Successfully!")
    print(f"  Name    : {name}")
    print(f"  Email   : {email}")
    print(f"  Platform: {platform}")
    print(f"  Total leads so far: {db['leads_captured']}")
    print("=" * 55)
    print("")
    return (
        f"Lead information for {name} ({email}) on {platform} has been captured successfully."
    )


# ─────────────────────────────────────────────────────────────
# 3. STATE DEFINITION
# ─────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages:  Annotated[List[BaseMessage], "Full conversation history"]
    intent:    str                           # Latest classified intent
    lead_info: Dict[str, str]               # {name, email, platform}
    next_step: str                           # Internal routing hint


# ─────────────────────────────────────────────────────────────
# 4. LLM SETUP (Gemini with Mock Fallback)
# ─────────────────────────────────────────────────────────────

class MockLLM:
    """
    Offline mock LLM — preserves full test coverage when no API key
    is available or when the free-tier quota is exhausted.
    """

    def invoke(self, prompt: str):
        prompt_lower = prompt.lower()

        # Extract the relevant user text from the prompt
        for marker in ["user input: ", "user message: ", "question: "]:
            if marker in prompt_lower:
                user_text = prompt_lower.split(marker)[-1]
                break
        else:
            user_text = prompt_lower

        # --- Intent classification ---
        if "classify" in prompt_lower:
            high_kw  = ["sign up", "join", "try", "pro plan", "buy", "get started", "subscribe"]
            price_kw = ["price", "cost", "plan", "pricing", "how much", "features"]
            greet_kw = ["hi", "hello", "hey", "good morning", "good evening"]
            if any(kw in user_text for kw in high_kw):
                return AIMessage(content="High-intent lead")
            elif any(kw in user_text for kw in price_kw):
                return AIMessage(content="Product or pricing inquiry")
            elif any(kw in user_text for kw in greet_kw):
                return AIMessage(content="Casual greeting")
            else:
                return AIMessage(content="Other")

        # --- RAG answer ---
        elif "knowledge base" in prompt_lower:
            return AIMessage(content=(
                "AutoStream offers two plans:\n"
                "* Basic Plan - $29/month: 10 videos/month, 720p resolution.\n"
                "* Pro Plan   - $79/month: Unlimited videos, 4K resolution, "
                "AI captions, and 24/7 Priority Support.\n\n"
                "Refund Policy: No refunds after 7 days of purchase."
            ))

        # --- Information extraction (JSON) ---
        elif "extract" in prompt_lower:
            info: Dict[str, str] = {"name": "", "email": "", "platform": ""}
            name_match = re.search(r"(?:my name is|i(?:'| a)?m)\s+([a-z]+)", user_text)
            if name_match:
                info["name"] = name_match.group(1).capitalize()
            email_match = re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", user_text)
            if email_match:
                info["email"] = email_match.group()
            for plat in ["youtube", "instagram", "tiktok", "twitter", "facebook", "linkedin"]:
                if plat in user_text:
                    info["platform"] = plat.capitalize()
                    break
            return AIMessage(content=json.dumps(info))

        # --- General / greeting response ---
        else:
            return AIMessage(content=(
                "Hello! I'm the AutoStream AI assistant. "
                "I can help you with pricing, features, and getting you started. "
                "What would you like to know?"
            ))


class FallbackLLM:
    """Wraps the real Gemini LLM and falls back to MockLLM on quota errors (429)."""

    def __init__(self, real_llm, mock_llm):
        self.real_llm  = real_llm
        self.mock_llm  = mock_llm
        self._use_mock = False

    def invoke(self, prompt: str):
        if self._use_mock:
            return self.mock_llm.invoke(prompt)
        try:
            return self.real_llm.invoke(prompt)
        except Exception as e:
            err = str(e).lower()
            if "429" in err or "quota" in err or "rate" in err:
                print("\n[WARNING] Gemini quota exhausted - switching to MockLLM.")
                self._use_mock = True
                return self.mock_llm.invoke(prompt)
            raise


# Initialise the LLM
_api_key = os.getenv("GOOGLE_API_KEY")
if _api_key:
    _real_llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0,
        google_api_key=_api_key,
    )
    llm = FallbackLLM(_real_llm, MockLLM())
    print("[INFO] Using Gemini 2.0 Flash (with MockLLM fallback on quota).")
else:
    print("[WARNING] GOOGLE_API_KEY not set - using MockLLM for full offline verification.")
    llm = MockLLM()


# ─────────────────────────────────────────────────────────────
# 5. GRAPH NODES
# ─────────────────────────────────────────────────────────────

def intent_classifier_node(state: AgentState) -> dict:
    """Node 1 - Classifies the user's latest message into one of four intents."""
    last_msg = state["messages"][-1].content

    prompt = f"""Classify the user's intent into EXACTLY one of the following categories:
1. "Casual greeting"
2. "Product or pricing inquiry"
3. "High-intent lead"  (user wants to sign up, try, subscribe, or join a plan)
4. "Other"

User Input: "{last_msg}"

Respond with ONLY the category name - no extra text."""

    response = llm.invoke(prompt)
    intent   = response.content.strip()
    print(f"  [INTENT] -> {intent}")
    return {"intent": intent}


def router_node(state: AgentState) -> str:
    """Conditional edge - routes to the correct next node based on intent."""
    intent    = state.get("intent", "")
    lead_info = state.get("lead_info", {})

    # If we already started collecting lead info, stay in that flow
    if any(lead_info.values()):
        return "lead_capture"
    if "high-intent lead" in intent.lower():
        return "lead_capture"
    if "product or pricing" in intent.lower():
        return "retrieve_rag"
    return "general_response"


def retrieve_rag_node(state: AgentState) -> dict:
    """Node 2 - Retrieves knowledge base context and answers pricing/product questions."""
    context = get_kb_context()
    query   = state["messages"][-1].content

    prompt = f"""You are a helpful AI assistant for AutoStream, a SaaS video editing platform.
Use ONLY the knowledge base below to answer the user's question accurately.
If the answer is not in the knowledge base, say so politely.

--- Knowledge Base ---
{context}
--- End of Knowledge Base ---

Question: {query}

Answer:"""

    response = llm.invoke(prompt)
    return {"messages": state["messages"] + [AIMessage(content=response.content)]}


def lead_capture_node(state: AgentState) -> dict:
    """
    Node 3 - Collects name, email, and platform step-by-step.
    Calls mock_lead_capture() ONLY once all three fields are gathered.
    """
    last_msg  = state["messages"][-1].content
    lead_info = dict(state.get("lead_info", {"name": "", "email": "", "platform": ""}))

    extraction_prompt = f"""Extract the following information from the user message if present.
Return a JSON object with keys: "name", "email", "platform".
If a value is not mentioned, return an empty string "" for that key.
JSON ONLY - no explanation.

Current known info: {json.dumps(lead_info)}
User Message: "{last_msg}"
"""
    try:
        raw   = llm.invoke(extraction_prompt).content
        match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if match:
            extracted = json.loads(match.group())
            for key, val in extracted.items():
                if val and not lead_info.get(key):
                    lead_info[key] = str(val).strip()
    except Exception as exc:
        print(f"  [Extraction warning] {exc}")

    # Check completeness
    if lead_info["name"] and lead_info["email"] and lead_info["platform"]:
        result = mock_lead_capture(
            lead_info["name"], lead_info["email"], lead_info["platform"]
        )
        reply = (
            f"Awesome! I've got everything I need.\n{result}\n"
            "Our team will reach out to you shortly. Welcome to AutoStream!"
        )
        return {
            "messages":  state["messages"] + [AIMessage(content=reply)],
            "lead_info": lead_info,
            "next_step": "END",
        }

    # Ask for missing fields
    missing = []
    if not lead_info["name"]:     missing.append("your full name")
    if not lead_info["email"]:    missing.append("your email address")
    if not lead_info["platform"]: missing.append("your creator platform (e.g. YouTube, Instagram)")

    reply = (
        "Great choice! To get you set up with AutoStream Pro, "
        f"I just need {', and '.join(missing)}. Could you share that?"
    )
    return {
        "messages":  state["messages"] + [AIMessage(content=reply)],
        "lead_info": lead_info,
    }


def general_response_node(state: AgentState) -> dict:
    """Node 4 - Handles greetings and other general conversation."""
    query  = state["messages"][-1].content
    prompt = (
        "You are a warm and professional AI assistant for AutoStream, "
        "an AI-powered video editing SaaS for content creators. "
        f"Respond naturally and helpfully to: {query}"
    )
    response = llm.invoke(prompt)
    return {"messages": state["messages"] + [AIMessage(content=response.content)]}


# ─────────────────────────────────────────────────────────────
# 6. LANGGRAPH CONSTRUCTION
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
# 7. INTERACTIVE CLI
# ─────────────────────────────────────────────────────────────

def run_agent():
    increment_session()   # Track every new conversation session
    db = _load_leads_db()
    print("")
    print("=" * 55)
    print("  AutoStream AI Agent -- Powered by LangGraph")
    print("  ServiceHive | Inflx Assignment")
    print("=" * 55)
    print(f"  Sessions so far : {db['total_sessions']}")
    print(f"  Leads captured  : {db['leads_captured']}")
    print("  Type 'exit' or 'quit' at any time to stop.")
    print("  Type 'leads' to view the leads dashboard.")
    print("")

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
            import subprocess, sys as _sys
            subprocess.run([_sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "view_leads.py")])
            continue

        state["messages"].append(HumanMessage(content=user_input))

        output = app.invoke(state)

        state["messages"]  = output["messages"]
        state["intent"]    = output.get("intent",    state["intent"])
        state["lead_info"] = output.get("lead_info", state["lead_info"])
        state["next_step"] = output.get("next_step", "")

        print(f"\nAgent: {output['messages'][-1].content}\n")

        if state["next_step"] == "END":
            print("  [Session complete - Lead fully captured!]")
            break


if __name__ == "__main__":
    # Ensure Unicode works on Windows terminals when run directly
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    run_agent()
