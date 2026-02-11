from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()

print("Total pages:", len(documents))

print("\n--- First Page Content ---\n")
print(documents[0].page_content)

print("\n--- Metadata ---\n")
print(documents[0].metadata)
