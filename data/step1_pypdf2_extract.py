import PyPDF2

pdf_path = "data/sample.pdf"

with open(pdf_path, "rb") as file:
    reader = PyPDF2.PdfReader(file)
    for i, page in enumerate(reader.pages):
        print(f"\n--- Page {i+1} ---")
        print(page.extract_text())
