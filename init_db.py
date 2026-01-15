import duckdb
from sentence_transformers import SentenceTransformer

conn = duckdb.connect('db/rag_vectors.duckdb')
conn.execute("INSTALL vss")
conn.execute("LOAD vss")
conn.execute("CREATE TABLE IF NOT EXISTS vectors (id INTEGER PRIMARY KEY, text TEXT, embedding FLOAT[], language TEXT)")

# Load models and insert sample data
en_model = SentenceTransformer('models/english')
tr_model = SentenceTransformer('models/turkish')

samples = [
    (1, "Artificial intelligence is transforming technology", "english", en_model),
    (2, "Machine learning helps computers learn from data", "english", en_model),
    (3, "Yapay zeka teknolojisi hızla gelişiyor", "turkish", tr_model),
    (4, "Makine öğrenimi verilerden öğrenir", "turkish", tr_model)
]

for id, text, lang, model in samples:
    embedding = model.encode(text).tolist()
    conn.execute("INSERT INTO vectors VALUES (?, ?, ?, ?)", [id, text, embedding, lang])

conn.close()
print("Database created with VSS extension and sample data inserted")
