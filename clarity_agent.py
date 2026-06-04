"""
Clarity Agent Node.

This agent is the first node in the research graph. It evaluates the user's
query to determine if it is specific enough to proceed with research. It
checks specifically if the query names a company and has a reasonably
focused question.
"""

import os
from dotenv import load_dotenv
from pathlib import Path
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from state import AgentState

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

api_key = os.getenv("GROQ_API_KEY")
model_name = "llama-3.1-8b-instant"

def clarity_agent(state: AgentState) -> dict:
    """
    Evaluates the clarity of the user's query.

    Args:
        state (AgentState): The current state of the agent, containing the user query.

    Returns:
        dict: A partial state dictionary updating only 'clarity_status' to 
              either 'clear' or 'needs_clarification'.
    """
    # Extract the user's query and conversation history from the current state
    query = state.get("query", "")
    messages = state.get("messages", [])

    llm = ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=0.0
    )

    # Define the system prompt for the model
    system_prompt = (
        "You are evaluating whether a query needs clarification.\n"
        "If messages history shows a company was already discussed in this conversation, "
        "any follow-up question about that same company is automatically CLEAR. "
        "Return clear immediately for follow-ups like 'What about their CEO?', "
        "'Tell me more', 'What are their competitors?' when a company is already "
        "established in history.\n\n"
        "Only return needs_clarification if:\n"
        "1. No company or topic has been established in conversation history AND\n"
        "2. The current query does not name a specific company\n\n"
        "Reply with EXACTLY one of the following strings:\n"
        "clear\n"
        "needs_clarification\n\n"
        "Do not include any other text, punctuation, or explanations in your response."
    )

    # Build the prompt: system prompt, then last 6 messages for context, then current query
    llm_messages = [SystemMessage(content=system_prompt)]
    
    # Include the last 6 messages from the conversation history so the model
    # can see if a company was already discussed in prior turns
    if messages:
        recent_messages = messages[-6:]
        history_lines = []
        for msg in recent_messages:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            history_lines.append(f"{role}: {msg.content}")
        history_text = "\n".join(history_lines)
        llm_messages.append(HumanMessage(
            content=f"CONVERSATION HISTORY:\n{history_text}\n\nCURRENT QUERY TO EVALUATE:\n{query}"
        ))
    else:
        llm_messages.append(HumanMessage(content=f"CURRENT QUERY TO EVALUATE:\n{query}"))

    # Invoke the model to classify the query
    response = llm.invoke(llm_messages)

    # Parse and clean the output from the model
    status = str(response.content).strip().lower()

    if status not in ["clear", "needs_clarification"]:
        status = "needs_clarification"

    return {"clarity_status": status}
