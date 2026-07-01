import numpy as np # type: ignore

def cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)

    return np.dot(vec1, vec2) / (
        np.linalg.norm(vec1) * np.linalg.norm(vec2)
    )

def retrieve_top_k_chunks(query_embedding, chunk_embeddings, chunks, k=3                                                                                                      ):
    scores = []
    top_chunks = []

    for embedding, chunk in zip(chunk_embeddings, chunks):
        score = cosine_similarity(query_embedding, embedding)
        scores.append((score, chunk))

    scores.sort(reverse=True)
    top_k = scores[:k]

    top_chunks = [chunk for score, chunk in top_k]

    return top_chunks