import faiss
import numpy as np

def create_faiss_index(chunk_embeddings):
    embeddings = np.array(chunk_embeddings).astype(np.float32)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index