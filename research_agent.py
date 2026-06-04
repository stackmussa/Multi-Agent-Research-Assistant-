"""
Research Agent Node.

This agent gathers information using the Tavily search tool based on the
user's query. It then uses Claude to synthesize the findings and assign
a confidence score to the results.
"""

import os
from dotenv import load_dotenv
from pathlib import Path
import re
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from state import AgentState
from tools.search import search_tool

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

api_key = os.getenv("GROQ_API_KEY")
model_name = "llama-3.1-8b-instant"


def research_agent(state: AgentState) -> dict:
    """
    Executes the research process using Tavily and Claude.

    Args:
        state (AgentState): The current state of the agent, containing the user query
                            and past messages.

    Returns:
        dict: A partial state dictionary updating 'research_findings',
              'confidence_score', and incrementing 'research_attempts'.
    """
    query = state.get("query", "")
    messages = state.get("messages", [])
    
    # Increment research attempts (defaults to 0 if not set)
    attempts = state.get("research_attempts", 0) + 1

    # Call the Tavily search tool
    try:
        raw_results = search_tool.invoke({"query": query})
    except Exception as e:
        raw_results = f"Error calling search tool: {str(e)}"

    llm = ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=0.0
    )

    # Define system prompt with instructions for parsing the confidence score
    system_prompt = (
        "You are a Research Synthesizer Agent.\n"
        "Your task is to take the user's query and the raw search results, "
        "and synthesize a coherent research summary.\n"
        "You have access to the conversation history context to understand what company or topic is being discussed.\n"
        "You must evaluate your confidence in the accuracy and completeness of the synthesized information "
        "on a scale of 0.0 to 10.0.\n"
        "Include this confidence score in your response exactly in this format on its own line at the very end:\n"
        "CONFIDENCE: <score>\n\n"
        "For example:\n"
        "CONFIDENCE: 8.5\n\n"
        "Provide your research summary first, and ensure the CONFIDENCE line is clearly formatted."
    )

    llm_messages = [SystemMessage(content=system_prompt)]
    
    # Include the last 6 messages from the conversation history
    if messages:
        recent_messages = messages[-6:]
        history_lines = []
        for msg in recent_messages:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            history_lines.append(f"{role}: {msg.content}")
        history_text = "\n".join(history_lines)
        
        human_content = (
            f"CONVERSATION HISTORY:\n{history_text}\n\n"
            f"Current User Query: {query}\n\n"
            f"Raw Search Results:\n{raw_results}\n\n"
            "Please synthesize these findings and provide your confidence score as instructed."
        )
    else:
        human_content = (
            f"Current User Query: {query}\n\n"
            f"Raw Search Results:\n{raw_results}\n\n"
            "Please synthesize these findings and provide your confidence score as instructed."
        )

    llm_messages.append(HumanMessage(content=human_content))

    # Invoke the model to synthesize the research
    response = llm.invoke(llm_messages)
    content = str(response.content)

    # Default fallback values
    confidence_score = 0.0
    findings = content
    
    # Parse the confidence score out of the model response
    match = re.search(r"CONFIDENCE:\s*([\d\.]+)", content, re.IGNORECASE)
    if match:
        try:
            confidence_score = float(match.group(1))
            # Remove the confidence line from the synthesized findings to keep it clean
            findings = re.sub(r"CONFIDENCE:\s*[\d\.]+\n?", "", content, flags=re.IGNORECASE).strip()
        except ValueError:
            # Keep score at 0.0 if parsing fails
            pass

    # Return partial state dictionary
    return {
        "research_findings": findings,
        "confidence_score": confidence_score,
        "research_attempts": attempts
    }
