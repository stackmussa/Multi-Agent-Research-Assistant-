"""
Entry point for the multi-agent research assistant.

This module imports the LangGraph StateGraph, compiles it,
and provides the CLI execution interface to handle multi-turn 
conversations and human-in-the-loop interrupts.
"""

import sys
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

# Load environment variables from .env file
load_dotenv()

# Import the compiled graph builder
from graph import build_graph

def main():
    # Build and compile the LangGraph workflow
    app = build_graph()
    
    # Configure fixed thread_id for multi-turn conversation memory
    config = {"configurable": {"thread_id": "cli_conversation_1"}}
    
    turn_counter = 1
    
    print("Welcome to the Multi-Agent Research Assistant!")
    print("Type 'quit' or 'exit' to end the session.\n")
    
    while True:
        try:
            # Read user query from terminal
            user_input = input(f"[Turn {turn_counter}] User: ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
            
        # Clean up input and check for exit commands
        user_input = user_input.strip()
        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye!")
            break
            
        if not user_input:
            continue
            
        # Prepare the initial state update for this turn
        # Pass only the current query in messages, and let LangGraph's MemorySaver
        # automatically append it to the persistent state
        inputs = {
            "query": user_input,
            "messages": [HumanMessage(content=user_input)],
            "research_attempts": 0,
            "clarity_status": None,
            "conversation_summary": None
        }
        
        # Handle potential "needs_clarification" interrupts with a loop
        while True:
            # Invoke the graph with the current inputs
            result_state = app.invoke(inputs, config)
            
            # Check if the Clarity Agent stopped the graph to ask for clarification
            if result_state.get("clarity_status") == "needs_clarification":
                print(f"\n[Turn {turn_counter}] Assistant: Could you please clarify? I need a specific company name and a focused question.")
                
                try:
                    clarification = input(f"[Turn {turn_counter}] User (clarification): ").strip()
                except (KeyboardInterrupt, EOFError):
                    print("\nExiting...")
                    sys.exit(0)
                    
                if clarification.lower() in ["quit", "exit"]:
                    print("Goodbye!")
                    sys.exit(0)
                
                if not clarification:
                    continue
                    
                # Update inputs with the clarification to re-invoke the graph
                # Setting clarity_status to "clear" bypasses the Clarity Agent
                inputs = {
                    "query": clarification,
                    "messages": [HumanMessage(content=clarification)],
                    "research_attempts": 0,
                    "clarity_status": "clear"
                }
            else:
                # The graph completed the full research cycle successfully
                final_response = result_state.get("final_response", "No response generated.")
                
                print(f"\n[Turn {turn_counter}] Assistant:")
                print(final_response)
                print("-" * 60)
                turn_counter += 1
                break

if __name__ == "__main__":
    main()
