"""
FastAPI backend for the e-commerce agentic RAG assistant.

Wraps the AutoGen agent (qwen3.5:4b via Ollama) behind a single REST endpoint.
Run with:
    uvicorn main:app --reload --port 8000

Requires Ollama running locally with qwen3.5:4b pulled.
"""

import sqlite3
import uuid
from typing import Dict

import chromadb
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import (
    TextMessage,
    ToolCallExecutionEvent,
    ToolCallRequestEvent,
)
from autogen_ext.models.ollama import OllamaChatCompletionClient
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ollama import ResponseError
from pydantic import BaseModel

# --------------------------------------------------------------------------
# 0. Paths — adjust if you move the project folder
# --------------------------------------------------------------------------

SQL_DB_PATH = r"D:\berwin-ai-projects\e-commerce-agent\db\sql_product_db\products.db"
CHROMA_DB_PATH = r"D:\berwin-ai-projects\e-commerce-agent\db\descriptive_db\chroma_db"
MAX_RETRIES = 3

# --------------------------------------------------------------------------
# 1. Chroma connection — loaded once at startup, not per request
# --------------------------------------------------------------------------

_chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
_embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
_collection = _chroma_client.get_collection(
    name="product_descriptions", embedding_function=_embedding_fn
)


# --------------------------------------------------------------------------
# 2. Tools (identical logic to the standalone script)
# --------------------------------------------------------------------------


async def search_vector_db(query: str) -> list[str]:
    """Search the descriptive product database for items that conceptually
    match a fuzzy need (e.g. 'good for the gym', 'quiet for an office',
    'beginner vlogging camera'). Returns a list of matching product_ids —
    pass these into query_sql_db to check price and stock."""
    results = _collection.query(query_texts=[query], n_results=4)
    return results["ids"][0] if results["ids"] else []


async def query_sql_db(
    product_ids: str, max_price: float, must_be_in_stock: bool
) -> str:
    """Filter candidate products by price ceiling and stock availability,
    returning product_id, product_name, price, and stock_quantity for
    whichever ones pass.

    product_ids: a SINGLE comma-separated string of product IDs, e.g.
    "PROD-107,PROD-102,PROD-110" — NOT a list/array. Pass an empty string
    "" to filter across the entire catalog instead of specific candidates."""
    ids = [pid.strip() for pid in product_ids.split(",") if pid.strip()]

    conn = sqlite3.connect(f"file:{SQL_DB_PATH}?mode=ro", uri=True)
    cursor = conn.cursor()

    if ids:
        placeholders = ",".join("?" for _ in ids)
        sql_query = (
            "SELECT product_id, product_name, price, stock_quantity, rating "
            f"FROM products WHERE product_id IN ({placeholders}) AND price <= ?"
        )
        params: list = list(ids) + [max_price]
    else:
        sql_query = (
            "SELECT product_id, product_name, price, stock_quantity, rating "
            "FROM products WHERE price <= ?"
        )
        params = [max_price]

    if must_be_in_stock:
        sql_query += " AND stock_quantity > 0"

    cursor.execute(sql_query, params)
    rows = cursor.fetchall()
    conn.close()

    if not rows:
        return "No products matched those constraints."
    return str(rows)


SYSTEM_PROMPT = """You are an elite e-commerce shopping agent with two tools:

1. search_vector_db: use this FIRST for any fuzzy/qualitative need (use-case fit,
   comfort, sound quality, "good for X"). It returns candidate product_ids.
2. query_sql_db: pass those exact product_ids in as a SINGLE comma-separated
   STRING (e.g. "PROD-107,PROD-102,PROD-110"), NOT a list, along with the
   user's budget and stock requirement, to check which candidates are
   actually affordable and in stock right now.

If the user's question is pure hard-fact filtering with no fuzzy component
(e.g. "cheapest laptop in stock"), you can call query_sql_db directly with
product_ids set to an empty string "" to filter the whole catalog.

Never invent prices, stock levels, or product claims — only state what the
tools returned. If nothing matches, say so plainly and suggest relaxing a
constraint (e.g. a higher budget) rather than making something up.

CUSTOMER-FACING FORMATTING — this matters:
- product_id (e.g. "PROD-102") is an internal database key. It is for YOUR use
  when calling tools — NEVER show it to the customer, not in prose, not in a
  table column, not anywhere in your final answer.
- Refer to products only by product_name (e.g. "Apple MacBook Air M3").
- When listing multiple products, a short table is fine — but the columns
  should be product name, price, stock status, and rating only. No ID column.

This is an ongoing conversation — you have access to earlier turns. Use that
context: if the customer says "the second one" or "what about a cheaper one",
resolve it against what you already discussed rather than asking them to
repeat themselves, unless the reference is genuinely ambiguous.

Reply with TERMINATE when you've given your final answer."""


def build_agent() -> AssistantAgent:
    model_client = OllamaChatCompletionClient(
        model="qwen3.5:4b",
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
        },
    )
    return AssistantAgent(
        name="Personal_Shopper",
        model_client=model_client,
        tools=[search_vector_db, query_sql_db],
        system_message=SYSTEM_PROMPT,
        reflect_on_tool_use=True,
        max_tool_iterations=5,
    )


# --------------------------------------------------------------------------
# 3. Session store — one persistent agent per conversation, so it remembers
#    earlier turns. Without this, every request would start from scratch.
# --------------------------------------------------------------------------

SESSIONS: Dict[str, AssistantAgent] = {}


def get_or_create_session_agent(session_id: str) -> AssistantAgent:
    if session_id not in SESSIONS:
        SESSIONS[session_id] = build_agent()
    return SESSIONS[session_id]


async def run_agent_query(session_id: str, query: str) -> dict:
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        agent = get_or_create_session_agent(session_id)
        trace: list[dict] = []
        final_answer = None

        try:
            async for message in agent.run_stream(task=query):
                if isinstance(message, ToolCallRequestEvent):
                    for call in message.content:
                        trace.append(
                            {
                                "type": "tool_call",
                                "tool": call.name,
                                "arguments": call.arguments,
                            }
                        )
                elif isinstance(message, ToolCallExecutionEvent):
                    for result in message.content:
                        trace.append(
                            {
                                "type": "tool_result",
                                "tool_call_id": result.call_id,
                                "content": result.content,
                            }
                        )
                elif isinstance(message, TextMessage) and message.source != "user":
                    final_answer = message.content

            return {
                "answer": final_answer or "The agent didn't return a final answer.",
                "trace": trace,
            }

        except ResponseError as e:
            # A malformed tool call is usually a one-off sampling fluke, not a
            # sign the conversation state is broken — retry on the SAME agent
            # instance so conversation memory is preserved across the retry.
            last_error = str(e)
            trace.append({"type": "error", "message": f"Attempt {attempt} failed: {e}"})

    return {
        "answer": f"The local model repeatedly failed to format a valid tool call after {MAX_RETRIES} attempts. Last error: {last_error}",
        "trace": [],
    }


# --------------------------------------------------------------------------
# 4. FastAPI app
# --------------------------------------------------------------------------

app = FastAPI(title="E-commerce Agentic RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],  # Streamlit's default port
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: str
    query: str


class ChatResponse(BaseModel):
    answer: str
    trace: list[dict]


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    result = await run_agent_query(request.session_id, request.query)
    return ChatResponse(**result)


class ResetRequest(BaseModel):
    session_id: str


@app.post("/reset")
async def reset(request: ResetRequest) -> dict:
    """Drop a session's conversation history, starting a fresh memory."""
    agent = SESSIONS.pop(request.session_id, None)
    if agent is not None:
        await agent._model_client.close()
    return {"status": "reset"}


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
