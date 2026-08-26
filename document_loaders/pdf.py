from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter




data = PyPDFLoader(
    "document_loaders/GRU.pdf"
)
docs = data.load()

print("Total pages: ",len(docs))

#print("\nPage 1 Content: \n")
#print(docs[0].page_content)

#print ("\nMetadata: \n")
#print(docs[0].metadata)

"""
for i, doc in enumerate(docs, start=1):
    print(f"\n{'=' * 50}")
    print(f"PAGE {i}")
    print('=' * 50)

    print(doc.page_content)
"""
"""
#Token Based Text splitter
splitter = TokenTextSplitter(
    chunk_size = 100,
    chunk_overlap = 10
)
chunks = splitter.split_documents(docs)
print("Total number of chunks: ",len(chunks))
print("Chunks:\n")
print(chunks[0].page_content)
"""
#Recursive text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 450,
    chunk_overlap = 10
)

chunks = splitter.split_documents(docs)
print("Total length of chunks: ",len(chunks))
print(chunks[0].page_content)