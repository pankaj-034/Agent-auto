# AutoStream AI Agent 🎬

> **ServiceHive | Inflx Assignment — Social-to-Lead Agentic Workflow**

A conversational AI agent that converts social media interactions into qualified business leads using **LangGraph**, **Gemini 1.5 Flash**, and a **RAG pipeline** backed by a local knowledge base.

---

## 📁 Project Structure

```
Agent-auto/
├── agent.py            # Core agent: intent classification, RAG, lead capture
├── test_agent.py       # Automated end-to-end test (no manual input needed)
├── knowledge_base.md   # Local RAG knowledge base (pricing, features, policies)
├── requirements.txt    # All Python dependencies
├── .env.example        # Template for environment variables
└── README.md           # This file
```

---

## 🚀 How to Run Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Your API Key
```bash
# Copy the example file
copy .env.example .env

# Edit .env and paste your Gemini API key:
# GOOGLE_API_KEY=your_actual_key_here
```
> Get a free key at: https://aistudio.google.com/app/apikey
>
> **No API key?** No problem — the agent automatically falls back to a full MockLLM that demonstrates the complete workflow offline.

### 3. Run the Interactive CLI Agent
```bash
python agent.py
```

### 4. Run the Automated Test (no input required)
```bash
python test_agent.py
```

---

## 🏗️ Architecture Explanation (~230 words)

This project uses **LangGraph** because it is purpose-built for managing stateful, cyclical AI workflows. Unlike a simple LangChain sequential chain or an autonomous AutoGen multi-agent setup, LangGraph gives us a **deterministic state machine**. Each node is a Python function, each edge is an explicit transition, and the conditional router decides the path at runtime — perfectly matching the requirements of a lead-funnel agent where user intent can shift between questions and commitment across multiple turns.

**State Management** is handled via a `TypedDict` called `AgentState`, which carries:
- `messages` – the full conversation history (preserving memory across 5–6 turns).
- `intent` – the latest classified intent (`Product or pricing inquiry`, `High-intent lead`, etc.).
- `lead_info` – a persistent buffer `{name, email, platform}` that accumulates across turns.
- `next_step` – an internal signal to determine when the session is complete.

The graph flow:
1. Every user message enters the `classify` node.
2. A `router_node` conditional edge branches to `retrieve_rag`, `lead_capture`, or `general_response`.
3. If a user is mid-lead-capture, the router keeps them in that path regardless of the latest intent, preventing data loss across turns.
4. `mock_lead_capture()` is only triggered inside `lead_capture_node` when **all three** fields are confirmed — never prematurely.

---

## 💬 WhatsApp Deployment with Webhooks

To deploy this agent to WhatsApp:

### Step 1 — Create a FastAPI Webhook Receiver
```python
from fastapi import FastAPI, Request
import httpx

api = FastAPI()

@api.post("/webhook")
async def whatsapp_webhook(req: Request):
    data    = await req.json()
    message = data["entry"][0]["changes"][0]["value"]["messages"][0]
    sender  = message["from"]           # WhatsApp phone number (used as thread ID)
    text    = message["text"]["body"]
    
    # Process through the LangGraph agent (load state from DB by sender)
    response_text = process_message(sender, text)
    
    # Reply via WhatsApp Cloud API
    async with httpx.AsyncClient() as client:
        await client.post(
            f"https://graph.facebook.com/v18.0/{PHONE_ID}/messages",
            headers={"Authorization": f"Bearer {WA_TOKEN}"},
            json={"messaging_product": "whatsapp", "to": sender,
                  "type": "text", "text": {"body": response_text}}
        )
    return {"status": "ok"}
```

### Step 2 — Persist State Per User
Replace the in-memory state dict with a **database-backed checkpointer** (LangGraph's `SqliteSaver` or `PostgresSaver`). Use the sender's WhatsApp number as the unique `thread_id` — the agent will remember the conversation history across hours or days.

### Step 3 — Register the Webhook with Meta
1. Go to Meta Developer Portal → Your App → WhatsApp → Webhooks.
2. Set the Callback URL to your deployed FastAPI server URL.
3. Set the Verify Token to a secret string; confirm the `GET /webhook` verification handshake.
4. Subscribe to `messages` events.

### Architecture Diagram
```
WhatsApp User
      │
      ▼
Meta Cloud API (Webhook POST)
      │
      ▼
FastAPI Server (/webhook)
      │
      ▼
LangGraph Agent (app.invoke)  ←──── State persisted in DB by thread_id
      │
      ▼
WhatsApp Cloud API (send reply)
      │
      ▼
WhatsApp User (receives response)
```

---

## 🤖 Agent Flow

```
User Message
     │
     ▼
[classify node]  → detects: Greeting / Pricing Inquiry / High-intent Lead
     │
     ▼ (conditional routing)
┌────────────────────────────────────┐
│  retrieve_rag    │  lead_capture   │  general_response
│  (RAG answer)   │  (collect info) │  (greet/chat)
└────────────────────────────────────┘
     │
     ▼
 All 3 lead fields collected?
   YES → mock_lead_capture() → END
    NO → ask for next missing field → wait for next turn
```

---

## 📦 Tech Stack

| Component          | Technology                    |
|--------------------|-------------------------------|
| Language           | Python 3.9+                   |
| Agentic Framework  | LangGraph                     |
| LLM                | Gemini 1.5 Flash              |
| RAG                | Local Markdown file           |
| State Management   | LangGraph `TypedDict` state   |
| Fallback LLM       | Custom MockLLM (offline mode) |
| Deployment-ready   | FastAPI + Uvicorn             |
