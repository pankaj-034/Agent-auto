# -*- coding: utf-8 -*-
"""
Automated test suite for the AutoStream AI Agent.
Simulates a complete conversation from greeting to lead capture.
Run with: python test_agent.py
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from agent import app
from langchain_core.messages import HumanMessage


def separator(label: str = ""):
    print("\n" + "-" * 55)
    if label:
        print(f"  {label}")
        print("-" * 55)


def test_full_flow():
    """
    Simulates the required conversation flow from the assignment spec:
    Step 1: Greeting + pricing question
    Step 2: Intent shift -> High-intent lead
    Step 3: Provide name
    Step 4: Provide email -> triggers mock_lead_capture()
    """
    state = {
        "messages":  [],
        "intent":    "",
        "lead_info": {"name": "", "email": "", "platform": ""},
        "next_step": "",
    }

    conversation_steps = [
        ("TURN 1 - Greeting & Pricing", "Hi! Can you tell me about your pricing?"),
        ("TURN 2 - Intent Shift",       "That sounds good. I want to try the Pro plan for my YouTube channel."),
        ("TURN 3 - Provide Name",       "My name is Pankaj"),
        ("TURN 4 - Provide Email",      "My email is pankaj@example.com"),
    ]

    separator("AutoStream Agent -- Automated Test Flow")

    for label, user_input in conversation_steps:
        separator(label)
        print(f"  [USER ]: {user_input}")

        state["messages"].append(HumanMessage(content=user_input))
        output = app.invoke(state)

        state["messages"]  = output["messages"]
        state["intent"]    = output.get("intent",    "")
        state["lead_info"] = output.get("lead_info", state["lead_info"])
        state["next_step"] = output.get("next_step", "")

        print(f"  [AGENT]: {output['messages'][-1].content}")
        print(f"  [INTENT]:    {state['intent']}")
        print(f"  [LEAD INFO]: {state['lead_info']}")

        if state["next_step"] == "END":
            separator("SUCCESS - Lead fully captured!")
            break

    # Final assertions
    assert state["lead_info"]["name"],     "FAIL: Name was not captured"
    assert state["lead_info"]["email"],    "FAIL: Email was not captured"
    assert state["lead_info"]["platform"], "FAIL: Platform was not captured"
    separator("All assertions passed!")


if __name__ == "__main__":
    test_full_flow()
