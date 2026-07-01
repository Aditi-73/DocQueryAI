from pdf_reader1 import extract_text_from_pdf
from utils.text_chunker2 import chunk_text
from embeddings3 import create_embedding
from retriever4 import cosine_similarity, retrieve_top_chunk

pdf_path = "C.pdf"
pdf_text = extract_text_from_pdf(pdf_path)

chunks = chunk_text(pdf_text, 1000)

chunk_embeddings = []

for chunk in chunks:
    embedding = create_embedding(chunk)
    chunk_embeddings.append(embedding)

query = "authentication mechanisms"
query_embedding = create_embedding(query)

scores = []
for chunk, embedding in zip(chunks, chunk_embeddings):
    score = cosine_similarity(
        query_embedding,
        embedding
    )
    scores.append((score, chunk))

scores.sort(reverse=True)

top_3 = scores[:3]

for score, chunk in top_3:
    print("=" * 80)
    print("Similarity:", score)
    print(chunk[:500])
