# Multi-Agent Research Assistant

The Multi-Agent Research Assistant is an autonomous, state-driven application designed to help business professionals extract targeted insights from the web. By utilizing a multi-agent architecture, specialized artificial intelligence agents collaborate to intelligently research, validate, and summarize critical business information in response to natural language queries. It solves the problem of information overload by delivering concise, highly accurate, and validated intelligence reports on demand.

## Motivation and Problem Statement

Researching a company manually across multiple web sources is inherently time-consuming and unstructured. Analysts often spend hours sifting through search results, verifying facts, and compiling fragmented data into a readable format. This project exists to automate that tedious process by breaking the research workflow into specialized agent responsibilities. Each agent handles exactly one distinct part of the pipeline—understanding the query, gathering data, checking for quality, and writing the final report. By orchestrating these agents, the system combines their outputs into a single, coherent, and rigorously validated answer.

## Tech Stack

| Technology | Version | Purpose |
|------------|---------|---------|
| Python | 3.11 | Core programming language for application logic |
| LangGraph | Latest | State orchestration, conditional routing, and agent memory |
| LangChain | Latest | LLM prompt templating and message structures |
| Groq API | LLaMA 3.1 8B Instant | Ultra-fast reasoning engine powering all intelligent agents |
| Tavily Search API | Latest | Real-time internet search and data extraction |
| python-dotenv | Latest | Secure management of environment variables and API keys |
| LangChain-Groq | Latest | Integration bridge between LangChain and the Groq LLM |

LangGraph was chosen specifically because it natively supports stateful multi-agent workflows with complex conditional routing between nodes. Its built-in memory via checkpointing is also exactly what a multi-turn research assistant requires to maintain conversational context without manually engineering database storage.

## System Architecture

The system operates as a directed graph where data flows continuously from the user through a sequence of specialized agents. Each node in the graph reads from and writes to a shared state dictionary, and conditional edges dictate the path of execution based on the agents' analytical outputs.

### Clarity Agent
The Clarity Agent is the entry point of the graph. It receives the user query and evaluates whether it contains a specific company name and a sufficiently focused question. It outputs either "clear" or "needs_clarification". If the query is deemed unclear, the graph routes to an interrupt that pauses execution and prompts the user for more information via the terminal. However, if the conversation history already establishes a named company, the agent automatically classifies follow-up questions like "What about their CEO?" as clear, bypassing unnecessary interruptions.

### Research Agent
The Research Agent is responsible for data acquisition. It performs live web searches using the Tavily API and passes the raw HTML and text results to the LLM to synthesize structured research findings. During synthesis, it instructs the LLM to self-assess its confidence on a scale of 0 to 10 and embeds that score into the text output for the next agent to evaluate. It simultaneously tracks how many research attempts have been made in the current turn to prevent infinite loops.

### Validator Agent
The Validator Agent serves as the quality assurance mechanism. It receives the synthesized research findings alongside the self-reported confidence score and assesses whether the compiled data is actually sufficient to answer the user's original question. It outputs exactly "sufficient" or "insufficient". If the data is insufficient and fewer than 3 attempts have been made, the graph loops back to the Research Agent to try again. This retry mechanism ensures the system does not return low-quality answers without aggressively trying to improve them first.

### Synthesis Agent
The Synthesis Agent is the final node in the execution graph. It takes the validated research findings and the full conversation history and generates a clean, well-structured response formatted specifically for a non-technical business audience. Once the report is written, it seamlessly appends the response to the persistent message history so that future turns in the conversation have the full context of the final answer.

## Essential Features

### Multi-Turn Conversation
The system uses LangGraph's MemorySaver checkpointer to persist conversation state across turns under a fixed thread ID. Every agent reads from the shared message history so follow-up questions are answered with full awareness of what was previously discussed. This completely eliminates the need for the user to repeat context on every single turn.

### Human-in-the-Loop Interrupt
When the Clarity Agent determines a query is too vague, the graph routes to the END node and control returns to the `main.py` execution script, which immediately prompts the user for clarification. The newly clarified query is then re-submitted to the graph with the `clarity_status` state variable already set to "clear", so the Clarity Agent is bypassed and processing continues directly from the Research Agent. This safely prevents infinite clarification loops.

### Conditional Routing
The graph uses LangGraph conditional edges to intelligently route execution between agents based on the specific output of each node. Routing decisions are continuously evaluated based on variables like `clarity_status`, `confidence_score`, `validation_result`, and `research_attempts`. Each routing function also includes a safe fallback mechanism in case a field is unexpectedly missing or malformed by the LLM.

### Retry Loop with Attempt Cap
The Validator Agent holds the authority to send the workflow back to the Research Agent if the gathered findings are deemed insufficient. This cyclical loop is strictly capped at a maximum of 3 attempts to prevent runaway API usage and graph lockups. After 3 attempts, the graph proceeds to the Synthesis node regardless, ensuring the user always receives a response.

## Project Structure

```text
research_assistant/
├── main.py                  # Entry point managing the CLI interface and Human-in-the-Loop logic
├── graph.py                 # Defines the LangGraph StateGraph, memory checkpointer, and conditional routing
├── state.py                 # Defines the TypedDict AgentState schema shared across all nodes
├── requirements.txt         # Lists all required Python dependencies
├── .env                     # Stores secret API keys securely (not committed to version control)
├── test_full_flow.py        # Automated test suite verifying the end-to-end functionality
├── tools/
│   └── search.py            # Wrapper for the Tavily API to execute live web searches
└── agents/
    ├── __init__.py          # Marks the agents directory as a Python package
    ├── clarity_agent.py     # Evaluates ambiguity and context to gatekeep the workflow
    ├── research_agent.py    # Gathers data via Tavily and synthesizes initial findings
    ├── validator_agent.py   # Assesses the quality of the research and determines routing
    └── synthesis_agent.py   # Formats the final validated data into a professional report
```

## Setup and Installation

Follow these steps to run the Multi-Agent Research Assistant locally:

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/research-assistant.git
   cd research-assistant
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**
   Create a `.env` file in the root directory. You will need API keys from [Groq](https://console.groq.com/keys) and [Tavily](https://tavily.com/). Both platforms offer generous free tiers.
   ```bash
   touch .env
   ```
   Add the following to your `.env` file:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   TAVILY_API_KEY=your_tavily_api_key_here
   ```

4. **Run the Application**
   ```bash
   python main.py
   ```

## Sample Interaction

```text
Welcome to the Multi-Agent Research Assistant!
Type 'quit' or 'exit' to end the session.

[Turn 1] User: Tell me about that company.

[Turn 1] Assistant: Could you please clarify? I need a specific company name and a focused question.
[Turn 1] User (clarification): What is Microsoft's latest revenue?

[Turn 1] Assistant:
Microsoft Corporation reported robust financial results for the quarter ended December 31, 2024. Total revenue reached $62.0 billion, representing an 18% increase year-over-year. This growth was heavily driven by the Microsoft Cloud segment, which generated $33.7 billion in revenue, up 24% year-over-year.
------------------------------------------------------------

[Turn 2] User: Who is their CEO?

[Turn 2] Assistant:
Microsoft's current Chief Executive Officer is Satya Nadella. He succeeded Steve Ballmer in 2014 and has been instrumental in shifting the company's focus toward cloud computing and artificial intelligence.
------------------------------------------------------------
```

## Challenges and Learning Outcomes

Building this system presented several complex technical challenges, primarily revolving around managing shared state across multiple autonomous agents. I had to deeply debug message duplication issues caused by LangGraph's `add_messages` reducer conflicting with manual history management, eventually solving it by carefully isolating where `HumanMessage` and `AIMessage` objects were appended to the state. Additionally, tuning the Clarity Agent's system prompt to correctly distinguish between vague, isolated queries and valid conversational follow-ups required precise prompt engineering and context window formatting.

Through this project, I learned how to design and orchestrate sophisticated multi-agent systems using LangGraph. I gained practical experience using prompt engineering to strictly control LLM output format, which is essential when an agent's string output dictates the conditional routing of the entire application. Furthermore, I learned how to integrate third-party APIs in a modular, maintainable way and handle real-world edge cases inherent in open-ended conversational AI systems.
