# Load PDF
# Split into chunks
# Create embeddings
# Store in Chroma

import re
import unicodedata

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


load_dotenv()


# -----------------------------
# CLEAN TEXT
# -----------------------------

def clean_text(text: str) -> str:

    # Normalize Unicode
    text = unicodedata.normalize("NFKC", text)

    # Remove characters that cannot be represented as ASCII
    text = text.encode(
        "ascii",
        "ignore"
    ).decode("ascii")

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# -----------------------------
# 1. LOAD PDF
# -----------------------------

loader = PyPDFLoader(
    r"F:\RAG\Fundamentals of Deep_learning.pdf"
)

documents = loader.load()


# -----------------------------
# 2. SPLIT DOCUMENTS
# -----------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)


# -----------------------------
# 3. CLEAN CHUNKS
# -----------------------------

for chunk in chunks:
    chunk.page_content = clean_text(
        chunk.page_content
    )


print("Pages:", len(documents))
print("Chunks:", len(chunks))

print("\nChunk 45:")
print(repr(chunks[45].page_content))


# -----------------------------
# 4. CREATE EMBEDDING MODEL
# -----------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B",
    encode_kwargs={
        "batch_size": 8
    }
)


# -----------------------------
# 5. TEST CHUNK 45
# -----------------------------

result = embeddings.embed_query(
    chunks[45].page_content
)

print("\nChunk 45 successfully embedded")


# -----------------------------
# 6. TEST ALL CHUNKS
# -----------------------------

for i, chunk in enumerate(chunks):

    try:

        embeddings.embed_query(
            chunk.page_content
        )

        if i % 50 == 0:
            print(f"Chunk {i} successful")

    except Exception as e:

        print(f"\nERROR at chunk {i}")

        print("Error:", e)

        print(
            "Content type:",
            type(chunk.page_content)
        )

        print(
            "Content:",
            repr(chunk.page_content[:500])
        )

        break

else:
    print("\nAll chunks successfully embedded!")


# -----------------------------
# 7. STORE IN CHROMA
# -----------------------------

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma-db"
)


print("\nVector database created successfully!")