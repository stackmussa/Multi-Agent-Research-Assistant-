"""
Defines and builds the LangGraph StateGraph for the research assistant.

This module connects all the agent nodes (Clarity, Research, Validator, Synthesis)
and sets up the edges/routing based on the AgentState.
"""

from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

from state import AgentState
from agents.clarity_agent import clarity_agent
from agents.research_agent import research_agent
from agents.validator_agent import validator_agent
from agents.synthesis_agent import synthesis_agent

def route_start(state: AgentState):
    """Routing logic at the start of the graph."""
    if state.get("clarity_status") == "clear":
        return "research"
    return "clarity"

def route_from_clarity(state: AgentState):
    """Routing logic after the Clarity Agent."""
    # If the query is clear, proceed to research; otherwise, interrupt/end
    if state.get("clarity_status") == "clear":
        return "research"
    else:
        return END

def route_from_validator(state: AgentState):
    """Routing logic after the Validator Agent."""
    # Proceed to synthesis if the research is sufficient OR if we hit the attempt limit
    if state.get("validation_result") == "sufficient" or state.get("research_attempts", 0) >= 3:
        return "synthesis"
    else:
        # Loop back to research for another attempt
        return "research"

def build_graph():
    """Builds, compiles, and returns the state graph."""
    
    # Initialize the state graph with our shared AgentState
    builder = StateGraph(AgentState)

    # Add all four agent nodes
    builder.add_node("clarity", clarity_agent)
    builder.add_node("research", research_agent)
    builder.add_node("validator", validator_agent)
    builder.add_node("synthesis", synthesis_agent)

    # Add conditional edge from START to dynamically route to research if already clear
    builder.add_conditional_edges(
        START,
        route_start,
        {
            "research": "research",
            "clarity": "clarity"
        }
    )

    # Add conditional edge from clarity -> research or END
    builder.add_conditional_edges(
        "clarity",
        route_from_clarity,
        {
            "research": "research",
            END: END
        }
    )

    # Add unconditional edge from research -> validator
    builder.add_edge("research", "validator")

    # Add conditional edge from validator -> synthesis or research loop
    builder.add_conditional_edges(
        "validator",
        route_from_validator,
        {
            "synthesis": "synthesis",
            "research": "research"
        }
    )

    # Add unconditional edge from synthesis -> END
    builder.add_edge("synthesis", END)

    # Initialize checkpointer for multi-turn conversation memory
    memory = MemorySaver()

    # Compile the graph into an executable LangChain Runnable
    graph = builder.compile(checkpointer=memory)

    return graph
