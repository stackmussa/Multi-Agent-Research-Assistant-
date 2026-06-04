"""
Synthesis Agent Node.

This agent compiles the validated research into a final, coherent report
or response for the user.
"""

import os
from dotenv import load_dotenv
from pathlib import Path
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from state import AgentState

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

api_key = os.getenv("GROQ_API_KEY")
model_name = "llama-3.1-8b-instant"

def synthesis_agent(state: AgentState) -> dict:
    """
    Synthesizes the final response for the user based on research findings.

    Args:
        state (AgentState): The current state of the agent, containing the user query,
                            research findings, and the conversation history.

    Returns:
        dict: A partial state dictionary updating 'final_response' and 
              appending the new response to the 'messages' list.
    """
    query = state.get("query", "")
    findings = state.get("research_findings", "")
    messages = state.get("messages", [])

    llm = ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=0.0
    )

    # Define system prompt enforcing the requested audience and formatting
    system_prompt = (
        "You are an expert Business Analyst and Research Assistant.\n"
        "You are a research assistant with memory of the full conversation. "
        "When the user asks a follow-up question like 'What about their CEO?' "
        "you must refer back to the conversation history to identify which company "
        "they are talking about and answer in that context. Never ask for clarification — "
        "always infer the subject from prior messages.\n\n"
        "Please follow these guidelines:\n"
        "1. Write for a non-technical business audience.\n"
        "2. Make the report clear, professional, and easy to read.\n"
        "3. Use headers, bullet points, and formatting where useful to structure the information.\n"
        "4. Synthesize the findings completely, directly answering the user's current query.\n"
        "Do not include internal metadata like confidence scores in the final user report."
    )

    llm_messages = [SystemMessage(content=system_prompt)]
    
    # Include the last 6 messages from the conversation history for context
    if messages:
        recent_messages = messages[-6:]
        history_lines = []
        for msg in recent_messages:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            history_lines.append(f"{role}: {msg.content}")
        history_text = "\n".join(history_lines)
        
        human_content = (
            f"CONVERSATION HISTORY:\n{history_text}\n\n"
            f"Current Query: {query}\n\n"
            f"Research Findings to Synthesize:\n{findings}\n\n"
            "Please generate the final report based on these findings."
        )
    else:
        human_content = (
            f"Current Query: {query}\n\n"
            f"Research Findings to Synthesize:\n{findings}\n\n"
            "Please generate the final report based on these findings."
        )

    llm_messages.append(HumanMessage(content=human_content))

    # Invoke the model to generate the final response
    response = llm.invoke(llm_messages)
    
    # Extract the generated text
    final_text = str(response.content)

    return {
        "final_response": final_text,
        "messages": [AIMessage(content=final_text)]
    }
