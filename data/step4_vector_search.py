from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load PDF
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()

# Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)

# Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create vector store
vector_db = FAISS.from_documents(chunks, embeddings)

# Ask a question
query = "What is this document mainly about?"
results = vector_db.similarity_search(query, k=2)

print("\n--- Search Results ---\n")
for i, doc in enumerate(results, start=1):
    print(f"Result {i}:\n")
    print(doc.page_content)
    print("-" * 40)
