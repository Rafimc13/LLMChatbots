# AI Data Factory Teaching Lab

This project is refactored into a small teaching lab with three progressively more advanced runs:

1. Basic chatbot with conversation memory and no tools.
2. Tool-enabled chatbot with three local tools and a validated output schema.
3. Agentic system built with the OpenAI Agents SDK, including an orchestrator and three specialist subagents.

## Project layout

- `src/chatbot.py`: Main CLI for selecting which lab case to run.
- `src/lab_cases/basic_chatbot.py`: Lab 1 implementation.
- `src/lab_cases/tool_chatbot.py`: Lab 2 implementation.
- `src/lab_cases/agentic_system.py`: Lab 3 implementation using `openai-agents`.
- `src/openai_wrapper.py`: Shared wrapper for text generation, structured outputs, embeddings, and tool loops.
- `src/instructions/prompts.py`: All chatbot and agent instructions.
- `src/tools/course_tools.py`: The three local tools used in Lab 2.
- `src/rag/simple_rag.py`: Simple local RAG pipeline used by the knowledge subagent.
- `data/rag_docs`: The 20 local documents indexed by the RAG pipeline, each stored in its own folder as a `README.md` file.
- `src/tests`: Unit tests for the teaching lab.

## Setup

1. Create or activate your Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your API key in `.env` or `secrets.env`:

```env
OPENAI_API_KEY=your_key_here
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_AGENT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

## Run the labs

Run one of the three cases from the project root:

```bash
python -m src.chatbot --case basic
python -m src.chatbot --case tools
python -m src.chatbot --case agentic
```

## Lab 1: Basic chatbot

Purpose:
- Show the minimum working chatbot.
- Demonstrate conversation memory by appending the previous turns.

Key concepts:
- system instructions
- chat history
- standard chat completion call

## Lab 2: Tool-enabled chatbot

Use case:
- Students ask about the lab schedule, course datasets, or rough training-time estimates.

Tools:
- `get_lab_schedule`
- `lookup_dataset`
- `estimate_training_time`

Output schema:
- final answer
- tools used
- confidence
- optional follow-up question

Key concepts:
- local function tools
- iterative tool loop
- schema validation with Pydantic

## Lab 3: Agentic system

Architecture:
- Orchestrator agent
- Requirements Analyst subagent
- Knowledge Researcher subagent with local RAG
- Response Composer subagent

RAG notes:
- The knowledge base contains 20 short markdown documents in `data/rag_docs`, each in a dedicated folder with a `README.md` file.
- If an OpenAI API key is available, retrieval uses embeddings.
- If no API key is available, retrieval falls back to lexical overlap so the local RAG logic still works for smoke testing.

Key concepts:
- `Agent`
- `Runner.run_sync`
- `SQLiteSession`
- subagents as tools
- retrieval-augmented generation

## Tests

The project now uses `src/tests` for unit tests covering:

- instruction loading
- course tools
- basic chatbot state handling
- tool-enabled chatbot behavior
- recursive RAG document loading and lexical retrieval
- CLI routing

Run the test suite with:

```bash
pytest
```

These tests do not call the OpenAI API.