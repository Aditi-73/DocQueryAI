import numpy as np

def retrieve_top_k_chunks(index, query_embedding, chunks, k=3):
    # FAISS expects a 2D float32 array
    query_embedding = np.array(query_embedding).astype(np.float32)
    query_embedding = query_embedding.reshape(1, -1)

    distances, indices = index.search(query_embedding, k)   # Search the index

    # top_chunks = []
    # for i in indices[0]:                  # indices[0] because we searched only ONE query
    #     top_chunks.append(chunks[i])

    top_chunks = [chunks[i] for i in indices[0]]

    return top_chunks