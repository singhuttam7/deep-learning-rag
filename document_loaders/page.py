from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import TokenTextSplitter



url = "https://www.apple.com/in/mac/"

data = WebBaseLoader(url)

docs = data.load()
print(docs[0].page_content)