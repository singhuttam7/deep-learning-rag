from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="",
     chunk_size=200,
     chunk_overlap = 20
    
     
)

loader = TextLoader(
    "document_loaders/notes.txt",
     encoding="utf-8",
    autodetect_encoding=True
)
document = loader.load()
chunks = splitter.split_documents(document)
print(len(chunks))

for i in chunks:
    print(i.page_content)
    print()
    
#print(document[0].page_content)
#print(len(document))