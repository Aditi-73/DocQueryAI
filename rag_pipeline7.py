from pdf_reader1 import extract_text_from_pdf
from utils.text_chunker2 import chunk_text
from embeddings3 import create_embedding
# from retriever4 import retrieve_top_k_chunks
from retriever_faiss4_1 import retrieve_top_k_chunks
from faiss_index8 import create_faiss_index
from gemini_client6 import ask_gemini


def build_prompt(question, top_chunks):

    context = ""

    for i, chunk in enumerate(top_chunks, start=1):
        context += f"\nChunk {i}:\n{chunk}\n"

    prompt = f"""
You are answering questions using only the provided context.

If the answer is not present in the context, respond with:

"I could not find the answer in the provided documents."

Context:
{context}

Question:
{question}
"""

    return prompt


# ---------------- PDF Processing ----------------

pdf_path = input("Enter the path to the PDF file: ")

pdf_text = extract_text_from_pdf(pdf_path)
print("Extracted text from PDF...")

chunks = chunk_text(pdf_text, chunk_size=1000)
print(f"Text chunked into {len(chunks)} chunks...")

chunk_embeddings = []

for chunk in chunks:
    embedding = create_embedding(chunk)
    chunk_embeddings.append(embedding)

print("Embeddings created for all chunks...")

# ---------------- FAISS Index Creation ----------------

index = create_faiss_index(chunk_embeddings)

print("FAISS index created.")

# ---------------- Question Loop ----------------

while True:

    question = input("Enter your question (or type 'exit' to quit): ")

    if question.lower() == "exit":
        break

    query_embedding = create_embedding(question)

    top_chunks = retrieve_top_k_chunks(index, query_embedding, chunks, k=3)

    print(f"Retrieved top {len(top_chunks)} relevant chunks...")

    # Debug: View retrieved chunks
    print("\n========== RETRIEVED CHUNKS ==========\n")

    for i, chunk in enumerate(top_chunks, start=1):
        print(f"\n--- Chunk {i} ---\n")
        print(chunk[:500])  # first 500 chars only

    print("\n======================================\n")

    prompt = build_prompt(question, top_chunks)

    print("Prompt built. Sending to Gemini API...")

    print("\n========== PROMPT ==========\n")
    print(prompt[:2000])
    print("\n============================\n")

    answer = ask_gemini(prompt)

    print("\n========== ANSWER ==========\n")
    print(answer)
    print("\n============================\n")