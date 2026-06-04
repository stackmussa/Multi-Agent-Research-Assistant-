import os
import uuid
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from graph import build_graph

# Load environment variables from .env file
load_dotenv()

def run_tests():
    print("Initializing graph...\n")
    app = build_graph()
    
    # ---------------------------------------------------------
    # Scenario 1: Ambiguous query trigger
    # ---------------------------------------------------------
    print("--- Scenario 1: Ambiguous query trigger ---")
    config1 = {"configurable": {"thread_id": str(uuid.uuid4())}}
    inputs1 = {
        "query": "Tell me about that company",
        "messages": [HumanMessage(content="Tell me about that company")],
        "research_attempts": 0,
        "clarity_status": None,
        "conversation_summary": None
    }
    
    print("  Input: 'Tell me about that company'")
    state1 = app.invoke(inputs1, config1)
    if state1.get("clarity_status") == "needs_clarification":
        print("  PASS: The clarity agent correctly identified the ambiguous query.")
    else:
        print(f"  FAIL: Expected needs_clarification, got {state1.get('clarity_status')}")

    # ---------------------------------------------------------
    # Scenario 2: Full pipeline with clear query
    # ---------------------------------------------------------
    print("\n--- Scenario 2: Full pipeline with clear query ---")
    config2 = {"configurable": {"thread_id": str(uuid.uuid4())}}
    inputs2 = {
        "query": "What are Apple's latest financial results?",
        "messages": [HumanMessage(content="What are Apple's latest financial results?")],
        "research_attempts": 0,
        "clarity_status": None,
        "conversation_summary": None
    }
    
    print("  Input: 'What are Apple's latest financial results?'")
    state2 = app.invoke(inputs2, config2)
    s2_clarity = state2.get("clarity_status")
    s2_findings = state2.get("research_findings")
    s2_final = state2.get("final_response")
    
    if s2_clarity == "clear" and s2_findings and s2_final:
        print("  PASS: The pipeline successfully routed a clear query through research and synthesis.")
    else:
        print(f"  FAIL: Pipeline did not complete as expected. Clarity: {s2_clarity}, Findings present: {bool(s2_findings)}, Final present: {bool(s2_final)}")

    # ---------------------------------------------------------
    # Scenario 3: Follow-up memory test
    # ---------------------------------------------------------
    print("\n--- Scenario 3: Follow-up memory test ---")
    # Using the same thread ID for both turns to test conversational memory
    thread_id = str(uuid.uuid4())
    config3 = {"configurable": {"thread_id": thread_id}}
    
    # Turn 1
    inputs3_turn1 = {
        "query": "What is Microsoft's revenue?",
        "messages": [HumanMessage(content="What is Microsoft's revenue?")],
        "research_attempts": 0,
        "clarity_status": None,
        "conversation_summary": None
    }
    print("  Turn 1 Input: 'What is Microsoft's revenue?'")
    app.invoke(inputs3_turn1, config3)
    
    # Turn 2
    inputs3_turn2 = {
        "query": "What about their CEO?",
        "messages": [HumanMessage(content="What about their CEO?")],
        "research_attempts": 0,
        "clarity_status": None,
        "conversation_summary": None
    }
    print("  Turn 2 Input: 'What about their CEO?'")
    state3_turn2 = app.invoke(inputs3_turn2, config3)
    
    s3_clarity = state3_turn2.get("clarity_status")
    s3_final = state3_turn2.get("final_response", "").lower()
    
    if s3_clarity == "clear":
        if "microsoft" in s3_final or "satya" in s3_final or "nadella" in s3_final:
            print("  PASS: Turn 2 was clear without asking, and the response correctly maintained the Microsoft context.")
        else:
            print("  FAIL: Turn 2 was clear, but the final response didn't mention Microsoft or the CEO.")
            print(f"  Response snippet: {s3_final[:100]}...")
    else:
        print(f"  FAIL: Turn 2 failed memory check and asked for clarification. Status: {s3_clarity}")

if __name__ == "__main__":
    run_tests()
