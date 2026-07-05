import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# --------------------------------------------------
# 1. Your descriptive product documents
# --------------------------------------------------

vector_db_documents = [
    {
        "id": "PROD-101",
        "metadata": {"category": "Headphones"},
        "text": "Sony WH-1000XM5 premium wireless noise-canceling headphones. Perfect for noisy open offices, remote work Zoom calls, and frequent flyers. Features 30-hour battery life and exceptional microphone quality. Users love the lightweight design, but note the earcups get warm during workouts.",
    },
    {
        "id": "PROD-102",
        "metadata": {"category": "Laptops"},
        "text": "Apple MacBook Air M3 laptop featuring a fanless, silent design. Ideal for college students, general typing, coding, and lightweight photo editing. Extremely thin body with up to 18 hours of battery life. Not recommended for heavy 3D rendering or intense gaming.",
    },
    {
        "id": "PROD-103",
        "metadata": {"category": "Laptops"},
        "text": "Dell XPS 13 ultraportable Windows laptop with a stunning infinity-edge display. Great for business professionals, writers, and students who value portability. Weighs under 2.6 lbs. Reviewers note it handles spreadsheets and multi-tasking well, but has limited port options.",
    },
    {
        "id": "PROD-104",
        "metadata": {"category": "Headphones"},
        "text": "Anker Soundcore Life Q30 budget-friendly over-ear headphones. Features hybrid active noise cancellation and custom EQ settings via an app. Incredible value for students or casual listeners on a budget. Battery lasts up to 40 hours. Material quality feels slightly plastic.",
    },
    {
        "id": "PROD-105",
        "metadata": {"category": "Cameras"},
        "text": "Sony Alpha 7 IV full-frame mirrorless camera. The ultimate tool for professional videographers, content creators, and wedding photographers. Excellent low-light performance, advanced autofocus, and 4K video recording. Bulky body, requires expensive lenses.",
    },
    {
        "id": "PROD-106",
        "metadata": {"category": "Cameras"},
        "text": "Canon EOS R50 compact mirrorless vlogging camera. Perfect for beginners, travel vloggers, and content creators starting out on YouTube. Offers easy automatic modes and a flip-out screen. Very lightweight but lacks advanced image stabilization.",
    },
    {
        "id": "PROD-107",
        "metadata": {"category": "Laptops"},
        "text": "Lenovo Legion 5 Pro high-performance gaming laptop. Equipped with a dedicated Nvidia RTX GPU making it a beast for AAA gaming, heavy 4K video editing, and 3D modeling. Heavy chassis with short 4-hour battery life. Runs loud under stress.",
    },
    {
        "id": "PROD-108",
        "metadata": {"category": "Headphones"},
        "text": "Bose QuietComfort Ultra immersive audio headphones. Industry-leading world-class noise cancellation, designed for luxury travel and pure comfort. Features spatial audio processing. Excellent for completely blocking out crying babies or engine drone.",
    },
    {
        "id": "PROD-109",
        "metadata": {"category": "Headphones"},
        "text": "Logitech G Pro X 2 wireless gaming headset. Engineered for competitive esports players. Features clear directional audio cues for tracking footsteps, and a detachable broadcast-grade mic. Not ideal for casual music listening or commuting.",
    },
    {
        "id": "PROD-110",
        "metadata": {"category": "Laptops"},
        "text": "HP Pavilion 15 everyday budget Windows laptop. Designed for basic household tasks, online classes, checking email, and streaming video. Features a numeric keypad. Build quality is standard, struggles with modern video games or video editing.",
    },
]


# --------------------------------------------------
# 2. Create persistent ChromaDB
# --------------------------------------------------

client = chromadb.PersistentClient(path="./chroma_db")


# --------------------------------------------------
# 3. Create local embedding function
# --------------------------------------------------

embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


# --------------------------------------------------
# 4. Create or open collection
# --------------------------------------------------

collection = client.get_or_create_collection(
    name="product_descriptions", embedding_function=embedding_function
)


# --------------------------------------------------
# 5. Extract data into separate lists
# --------------------------------------------------

ids = [doc["id"] for doc in vector_db_documents]

documents = [doc["text"] for doc in vector_db_documents]

metadatas = [doc["metadata"] for doc in vector_db_documents]


# --------------------------------------------------
# 6. Store documents in ChromaDB
# --------------------------------------------------

collection.upsert(ids=ids, documents=documents, metadatas=metadatas)


print("Vector database created successfully!")
print("Total documents:", collection.count())
