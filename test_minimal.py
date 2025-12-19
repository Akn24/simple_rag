#!/usr/bin/env python3
"""
Minimal test to verify pgvector similarity search
"""
import psycopg2
from sentence_transformers import SentenceTransformer

print("=" * 80)
print("MINIMAL PGVECTOR TEST")
print("=" * 80)

# Step 1: Connect WITHOUT pgvector registration
print("\n1. Testing WITHOUT pgvector registration...")
conn1 = psycopg2.connect(host='localhost', port=5532, database='ai', user='ai', password='ai')
embedder = SentenceTransformer('all-MiniLM-L6-v2')
query_vec = embedder.encode(["Thai recipes"])[0]

try:
    with conn1.cursor() as cur:
        cur.execute("""
            SELECT content, 1 - (embedding <=> %s::vector) as similarity
            FROM pdf_embeddings
            ORDER BY embedding <=> %s::vector
            LIMIT 3
        """, (query_vec.tolist(), query_vec.tolist()))
        results = cur.fetchall()
        print(f"   Results: {len(results)}")
        if results:
            print(f"   First result similarity: {results[0][1]:.4f}")
except Exception as e:
    print(f"   Error: {e}")
conn1.close()

# Step 2: Connect WITH pgvector registration  
print("\n2. Testing WITH pgvector registration...")
try:
    from pgvector.psycopg2 import register_vector
    conn2 = psycopg2.connect(host='localhost', port=5532, database='ai', user='ai', password='ai')
    register_vector(conn2)
    
    with conn2.cursor() as cur:
        cur.execute("""
            SELECT content, 1 - (embedding <=> %s) as similarity
            FROM pdf_embeddings
            ORDER BY embedding <=> %s
            LIMIT 3
        """, (query_vec, query_vec))
        results = cur.fetchall()
        print(f"   Results: {len(results)}")
        if results:
            for i, (content, sim) in enumerate(results[:3], 1):
                print(f"\n   Result {i}:")
                print(f"   Similarity: {sim:.4f}")
                print(f"   Content: {content[:150]}...")
    conn2.close()
    print("\nSUCCESS! pgvector is working!")
except ImportError:
    print("pgvector not installed! Run: pip install pgvector")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "=" * 80)