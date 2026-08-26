
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rich.console import Console
from rich.panel import Panel

load_dotenv()
"""
text loader

loader = TextLoader("document_loade
txt",
 encoding="utf-8",
 autodetect_encoding=True          
)
document = loader.load()


template = ChatPromptTemplate.from_
    [
        ("system",
          "You are an AI that summa
given text. "
            "Provide a clear, conci
well-structured summary
            "Use simple headings an
paragraphs."
            "Remove all markdown"),
        ("human", "{document}")
    ]
)
model = ChatMistralAI(
    model = "mistral-small-latest"
)
prompt = template.format_messages(d
document[0].page_content)


response = model.invoke(prompt)


#create console
console = Console()
#print beautifully
console.print(
    Panel(
        response.content,
        title = "DOCUMENT SUMMARY",
        border_style="green",
        padding = (1,2)
    )
)

"""
#PDF loader
loader = PyPDFLoader(r"F:\RAG\Fundamentals of Deep_learning.pdf") 

documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 100
)
chunks = splitter.split_documents(documents)

template = ChatPromptTemplate.from_messages(
    [
        ("system",
          "You are an AI that summarizes the given text. "
            "Provide a clear, concise, and well-structured summary."
            "Use simple headings and paragraphs."
            "Remove all markdown"),
        ("human", "{documents}")
    ]
)
model = ChatMistralAI(
    model = "mistral-small-latest"
)
prompt = template.format_messages(documents = documents)

response = model.invoke(prompt)

#create console
console = Console()
#print beautifully
console.print(
    Panel(
        response.content,
        title = "DOCUMENT SUMMARY",
        border_style="green",
        padding = (1,2)
    )
)


print("Total number of Documents: ",len(documents))
