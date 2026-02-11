from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load PDF
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

# Split into chunks
chunks = text_splitter.split_documents(documents)

print("Total chunks created:", len(chunks))

print("\n--- Sample Chunk ---\n")
print(chunks[0].page_content)
