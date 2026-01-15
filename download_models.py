from sentence_transformers import SentenceTransformer

# Download English model
print("Downloading English model...")
english_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
english_model.save('models/english')

# Download Turkish model
print("Downloading Turkish model...")
turkish_model = SentenceTransformer('emrecan/bert-base-turkish-cased-mean-nli-stsb-tr')
turkish_model.save('models/turkish')

print("Models downloaded successfully!")
