import chromadb

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


# Same embedding model
embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


# Open existing Chroma database
client = chromadb.PersistentClient(path="./chroma_db")


# Open existing collection
collection = client.get_collection(
    name="product_descriptions", embedding_function=embedding_function
)


# Semantic search
results = collection.query(
    query_texts=["I need headphones for working in a noisy office"], n_results=1
)


print(results)
