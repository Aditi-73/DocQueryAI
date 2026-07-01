from pypdf import PdfReader
from utils.text_chunker2 import chunk_text

pdf_path = "C.pdf"
reader = PdfReader(pdf_path)

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

# print("Number of pages: ",len(reader.pages))

# first_page = reader.pages[3]
# text = first_page.extract_text()
# print("\n----- PAGE 1 TEXT -----\n")
# print(text) 
    
# pdf_text = extract_text_from_pdf(pdf_path)
# print("\n----- FULL PDF TEXT -----\n")
# print(pdf_text)

pdf_text = extract_text_from_pdf(pdf_path)

chunks = chunk_text(pdf_text, 1000)

# print("Number of chunks:", len(chunks))

# print("\nFirst Chunk:\n")
# print(chunks[0])