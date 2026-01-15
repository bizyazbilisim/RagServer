import duckdb
from sentence_transformers import SentenceTransformer

conn = duckdb.connect('db/rag_vectors.duckdb')
conn.execute("LOAD vss")

# Load models
en_model = SentenceTransformer('models/english')
# tr_model = SentenceTransformer('models/turkish')

# Test query
query = "What is AI?"
query_embedding = en_model.encode(query).tolist()

# Find similar vectors
results = conn.execute("""
    SELECT id, text, language, array_cosine_similarity(CAST(embedding AS FLOAT[384]), CAST(? AS FLOAT[384])) as similarity
    FROM vectors
    WHERE language = 'english'
    ORDER BY similarity DESC
    LIMIT 3
""", [query_embedding]).fetchall()

print(f"Query: {query}\n")
for id, text, lang, sim in results:
    print(f"[{sim:.4f}] {text}")

conn.close()
