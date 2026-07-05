import os
import asyncio
import sqlite3
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.ollama import OllamaChatCompletionClient

# 1. ADD THESE TWO LINES AT THE VERY TOP OF YOUR FILE:
import nest_asyncio

nest_asyncio.apply()
# Set your database paths
SQL_DB_PATH = r"D:\berwin-ai-projects\e-commerce-agent\db\sql_product_db\products.db"
CHROMA_DB_PATH = r"D:\berwin-ai-projects\e-commerce-agent\db\descriptive_db\chroma_db"


# =====================================================================
# 1. THE TOOLS (Normal Python Functions)
# =====================================================================
# Notice we added 'async' to these functions for the new framework
async def search_vector_db(query: str) -> list:
    """Searches the vector database for conceptual product fits and returns matching product IDs."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    emb_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    collection = client.get_collection(
        name="product_descriptions", embedding_function=emb_fn
    )

    results = collection.query(query_texts=[query], n_results=4)
    return results["ids"][0] if results["ids"] else []


async def query_sql_db(
    product_ids: list, max_price: float, must_be_in_stock: bool
) -> str:
    """Filters product items by price, stock levels, and basic ratings from the SQL database."""
    if not product_ids:
        return "No candidate products provided."

    conn = sqlite3.connect(SQL_DB_PATH)
    cursor = conn.cursor()

    placeholders = ",".join("?" for _ in product_ids)
    sql_query = f"SELECT product_id, product_name, price, stock_quantity FROM products WHERE product_id IN ({placeholders}) AND price <= ?"

    params = list(product_ids) + [max_price]
    if must_be_in_stock:
        sql_query += " AND stock_quantity > 0"

    cursor.execute(sql_query, params)
    rows = cursor.fetchall()
    conn.close()

    return str(rows)


# =====================================================================
# 2. THE NEW AUTOGEN SETUP
# =====================================================================
async def main():
    # 1. Connect to the LLM (Requires OPENAI_API_KEY in your environment variables)
    # 1. Connect to the local Ollama client with explicit capability instructions
    model_client = OllamaChatCompletionClient(
        model="qwen3.5:4b",
        model_info={
            "vision": False,
            "function_calling": True,  # Critical for Agentic RAG tool use!
            "json_output": True,
            "family": "unknown",  # Tells AutoGen to treat it as a generic model
        },
    )
    # 2. Create the Agent and give it the tools directly
    personal_shopper = AssistantAgent(
        name="Personal_Shopper",
        model_client=model_client,
        tools=[
            search_vector_db,
            query_sql_db,
        ],  # Hands the Python functions to the agent
        system_message="""You are an elite e-commerce shopping agent. 
        1. Call 'search_vector_db' using context keywords to find products that conceptually match.
        2. Pass those exact Product IDs into 'query_sql_db' along with the user's budget rules.
        3. Evaluate the final results. If no items match, alter your keywords or look for alternative models.
        """,
        max_tool_iterations=5,  # This stops infinite loops! It can only self-correct 5 times.
    )

    # 3. The test question (Asking for a gaming laptop that we know is out of stock!)
    test_query = "Find me a high-performance laptop for AAA gaming. My absolute max budget is $1500 and it must be in stock today."

    print("Starting Agentic Loop...\n")
    # Console wrapper prints the agent's internal thoughts and tool calls nicely to the terminal
    await Console(personal_shopper.run_stream(task=test_query))


if __name__ == "__main__":
    # The new framework requires asyncio to run
    asyncio.run(main())
