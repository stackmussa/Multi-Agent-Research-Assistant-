"""
FastAPI server wrapping the LangGraph multi-agent research assistant.

Exposes HTTP endpoints so the frontend can communicate with the
LangGraph backend via JSON over REST.
"""

import os
import traceback
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables before any other imports that might need them
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage

from graph import build_graph

# ── App Setup ──
app = FastAPI(
    title="ARIA Research Assistant API",
    description="Multi-agent research assistant powered by LangGraph and Groq",
    version="1.0.0"
)

# Enable CORS for frontend development (allow all origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Compile the LangGraph app once at startup
graph_app = build_graph()


# ── Request / Response Models ──
class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ChatResponse(BaseModel):
    clarity_status: str | None = None
    final_response: str | None = None
    agent_trace: list[str] = []
    research_attempts: int = 0
    confidence_score: float | None = None


class HistoryMessage(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage]


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None


# ── Endpoints ──
@app.get("/health")
def health_check():
    """Simple health check endpoint."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Process a user message through the LangGraph multi-agent pipeline.
    Uses thread_id for per-session persistent memory via the MemorySaver checkpointer.
    """
    try:
        config = {"configurable": {"thread_id": req.thread_id}}

        inputs = {
            "query": req.message,
            "messages": [HumanMessage(content=req.message)],
            "research_attempts": 0,
            "clarity_status": None,
            "conversation_summary": None,
        }

        # Invoke the compiled graph
        result_state = graph_app.invoke(inputs, config)

        # Determine which agents actually ran by inspecting state fields
        agent_trace = []
        clarity = result_state.get("clarity_status")
        if clarity is not None:
            agent_trace.append("clarity")
        if result_state.get("research_findings") is not None:
            agent_trace.append("research")
        if result_state.get("validation_result") is not None:
            agent_trace.append("validator")
        if result_state.get("final_response") is not None:
            agent_trace.append("synthesis")

        return ChatResponse(
            clarity_status=clarity,
            final_response=result_state.get("final_response"),
            agent_trace=agent_trace,
            research_attempts=result_state.get("research_attempts", 0),
            confidence_score=result_state.get("confidence_score"),
        )

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/clarify", response_model=ChatResponse)
def chat_clarify(req: ChatRequest):
    """
    Re-invoke the graph after a clarification, bypassing the Clarity Agent
    by setting clarity_status to 'clear' upfront.
    """
    try:
        config = {"configurable": {"thread_id": req.thread_id}}

        inputs = {
            "query": req.message,
            "messages": [HumanMessage(content=req.message)],
            "research_attempts": 0,
            "clarity_status": "clear",
            "conversation_summary": None,
        }

        result_state = graph_app.invoke(inputs, config)

        agent_trace = ["research"]
        if result_state.get("validation_result") is not None:
            agent_trace.append("validator")
        if result_state.get("final_response") is not None:
            agent_trace.append("synthesis")

        return ChatResponse(
            clarity_status="clear",
            final_response=result_state.get("final_response"),
            agent_trace=agent_trace,
            research_attempts=result_state.get("research_attempts", 0),
            confidence_score=result_state.get("confidence_score"),
        )

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/{thread_id}", response_model=HistoryResponse)
def get_history(thread_id: str):
    """
    Retrieve the full message history for a given thread_id
    from the LangGraph MemorySaver checkpointer.
    """
    try:
        config = {"configurable": {"thread_id": thread_id}}
        state = graph_app.get_state(config)

        if state is None or state.values is None:
            return HistoryResponse(thread_id=thread_id, messages=[])

        raw_messages = state.values.get("messages", [])
        history = []
        for msg in raw_messages:
            if isinstance(msg, HumanMessage):
                history.append(HistoryMessage(role="user", content=msg.content))
            elif isinstance(msg, AIMessage):
                history.append(HistoryMessage(role="assistant", content=msg.content))

        return HistoryResponse(thread_id=thread_id, messages=history)

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ── Run with Uvicorn ──
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
