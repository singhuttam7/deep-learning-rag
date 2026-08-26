from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document

docs = [
    Document(
        page_content="Python is widely used in Artificial Intelligence.",
        metadata={
            "source": "AI Notes",
            "topic": "Python",
            "category": "Programming"
        }
    ),

    Document(
        page_content="Pandas is used for data analysis in Python.",
        metadata={
            "source": "Data Science Notes",
            "topic": "Pandas",
            "category": "Data Analysis"
        }
    ),

    Document(
        page_content="Neural networks are used in deep learning.",
        metadata={
            "source": "Deep Learning Notes",
            "topic": "Neural Networks",
            "category": "Deep Learning"
        }
    )
]



embeddings = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B"
)

vectorStore = Chroma.from_documents(
    documents= docs,
    embedding=embeddings,
    persist_directory="chroma2-db"

)
#Retrieve documents from chroma using similarity_search()
response = vectorStore.similarity_search("What is used for data analysis?",k = 2)

for r in response:
    print(r.page_content)
    print(r.metadata)

#Retrieve documents from chroma using as_retriever()
#Convert your vector store into a Retriever
retriever = vectorStore.as_retriever(
    search_kwargs = {"k":2}
)


docs = retriever.invoke("Explain deep learning")

for d in docs:
    print(d.page_content)
    print(d.metadata)