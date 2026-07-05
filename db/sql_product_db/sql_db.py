import sqlite3

# Creates products.db in your current folder
conn = sqlite3.connect("products.db")
cursor = conn.cursor()

# Create table
cursor.execute("""
CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY,
    product_name TEXT,
    brand TEXT,
    category TEXT,
    price REAL,
    stock_quantity INTEGER,
    rating REAL
)
""")

# Insert data
products = [
    ("PROD-101", "Sony WH-1000XM5", "Sony", "Headphones", 398.00, 14, 4.8),
    ("PROD-102", "Apple MacBook Air M3", "Apple", "Laptops", 1099.00, 25, 4.9),
    ("PROD-103", "Dell XPS 13", "Dell", "Laptops", 899.00, 8, 4.4),
    ("PROD-104", "Anker Soundcore Life Q30", "Anker", "Headphones", 79.99, 50, 4.6),
    ("PROD-105", "Sony Alpha 7 IV", "Sony", "Cameras", 2499.00, 3, 4.7),
    ("PROD-106", "Canon EOS R50", "Canon", "Cameras", 679.00, 12, 4.5),
    ("PROD-107", "Lenovo Legion 5 Pro", "Lenovo", "Laptops", 1399.00, 0, 4.7),
    ("PROD-108", "Bose QuietComfort Ultra", "Bose", "Headphones", 429.00, 18, 4.7),
    ("PROD-109", "Logitech G Pro X 2", "Logitech", "Headphones", 249.00, 7, 4.3),
    ("PROD-110", "HP Pavilion 15", "HP", "Laptops", 599.00, 30, 4.1),
]

cursor.executemany(
    """
INSERT OR REPLACE INTO products
VALUES (?, ?, ?, ?, ?, ?, ?)
""",
    products,
)

# Save changes permanently
conn.commit()

# Close database
conn.close()

print("Database saved successfully as products.db")
