from sentence_transformers import SentenceTransformer # type: ignore

print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded.")

# text = "JWT authentication secures APIs"
# embedding = model.encode(text)
# print("Embedding length:", len(embedding))
# print(embedding[:10])

def create_embedding(text):
    return model.encode(text)