"""
Agentic RAG for the e-commerce assistant — modern AutoGen (autogen-agentchat 0.4+)
running fully locally against Ollama.

Requirements:
    pip install "autogen-agentchat" "autogen-ext[ollama]" chromadb sentence-transformers nest_asyncio
    ollama pull qwen3.5:4b
    ollama serve          (must be running before you start this script)
"""

import asyncio
import sqlite3

import chromadb
import nest_asyncio
from ollama import ResponseError
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.ollama import OllamaChatCompletionClient
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

nest_asyncio.apply()

MAX_RETRIES = 3  # how many times to retry a single question if the model
# emits a malformed tool call (Ollama 500 XML parse error)

# --------------------------------------------------------------------------
# 0. Paths — adjust if you move the project folder
# --------------------------------------------------------------------------

SQL_DB_PATH = r"D:\berwin-ai-projects\e-commerce-agent\db\sql_product_db\products.db"
CHROMA_DB_PATH = r"D:\berwin-ai-projects\e-commerce-agent\db\descriptive_db\chroma_db"

# --------------------------------------------------------------------------
# 1. Load the Chroma collection once at module import (not inside the tool,
#    so it isn't re-opened from disk on every single call)
# --------------------------------------------------------------------------

_chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
_embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
_collection = _chroma_client.get_collection(
    name="product_descriptions", embedding_function=_embedding_fn
)


# --------------------------------------------------------------------------
# 2. Tools — async functions, AutoGen builds the tool schema straight from
#    the type hints + docstring, so keep both accurate.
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
    # Parse the comma-separated string ourselves — this keeps the argument
    # a plain string, which small local models format far more reliably
    # than nested list/array syntax.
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


# --------------------------------------------------------------------------
# 3. Model client + agent
# --------------------------------------------------------------------------


def build_agent() -> AssistantAgent:
    model_client = OllamaChatCompletionClient(
        model="qwen2.5:7b-instruct",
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
        system_message="""You are an elite e-commerce shopping agent with two tools:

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
Reply with TERMINATE when you've given your final answer.""",
        reflect_on_tool_use=True,  # have the model write a clean final summary
        max_tool_iterations=5,  # allow multi-step tool chaining + self-correction
    )


# --------------------------------------------------------------------------
# 4. Try it
# --------------------------------------------------------------------------


async def main() -> None:
    test_queries = [
        "Find me a high-performance laptop for AAA gaming. My absolute max budget is $1500 and it must be in stock today.",
        "I need headphones good for working out at the gym, ideally under $300 and in stock.",
        "What's the cheapest laptop that's currently in stock?",
    ]

    for query in test_queries:
        print("\n" + "=" * 70)
        print("Q:", query)
        print("=" * 70)

        for attempt in range(1, MAX_RETRIES + 1):
            agent = build_agent()  # fresh agent per attempt -> no stale/broken state
            try:
                await Console(agent.run_stream(task=query))
                break  # succeeded, move on to the next question
            except ResponseError as e:
                print(
                    f"\n[!] Ollama tool-call parse error on attempt {attempt}/{MAX_RETRIES}: {e}"
                )
                if attempt == MAX_RETRIES:
                    print(
                        "[!] Giving up on this question after repeated malformed tool calls."
                    )
            finally:
                await agent._model_client.close()


if __name__ == "__main__":
    asyncio.run(main())
