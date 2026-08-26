from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.rule import Rule

load_dotenv()

# Create console
console = Console()


# ==============================
# LOAD EMBEDDING MODEL
# ==============================

console.print(
    Panel(
        "[bold cyan]Loading Embedding Model...[/bold cyan]",
        title="🧠 RAG SYSTEM",
        border_style="cyan"
    )
)

embedding_model = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B"
)


# ==============================
# LOAD CHROMA DATABASE
# ==============================

console.print(
    "[yellow]📂 Loading Chroma Vector Database...[/yellow]"
)

vectorstore = Chroma(
    persist_directory="chroma-db",
    embedding_function=embedding_model
)


# ==============================
# CREATE RETRIEVER
# ==============================

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)


# ==============================
# LOAD LLM
# ==============================

console.print(
    "[magenta]🤖 Connecting to Mistral AI...[/magenta]"
)

llm = ChatMistralAI(
    model="mistral-small-latest"
)


# ==============================
# PROMPT TEMPLATE
# ==============================

prompt = ChatPromptTemplate.from_messages(

    [
        (
            "system",
            """
You are a helpful AI assistant.

Use only the provided context to answer the question.

If the answer is not present in the context, say:

"I could not find the answer in the document."

Answer clearly and in a well-structured format.
Use bullet points or numbered lists when appropriate.
"""
        ),

        (
            "human",
            """
Context:
{context}

Question:
{question}
"""
        )
    ]
)


# ==============================
# START MESSAGE
# ==============================

console.print()

console.print(
    Panel(
        """
[bold green]RAG SYSTEM READY! 🚀[/bold green]

Ask questions about your document.

[bold yellow]Type 0 to exit the chatbot.[/bold yellow]
        """,
        title="📚 DOCUMENT AI ASSISTANT",
        border_style="green"
    )
)


# ==============================
# CHAT LOOP
# ==============================

while True:

    console.print()

    query = console.input(
        "[bold cyan]You ❯ [/bold cyan]"
    )

    # Exit condition
    if query.strip() == "0":

        console.print()

        console.print(
            Panel(
                "[bold red]👋 Thank you for using the RAG Assistant![/bold red]",
                title="Goodbye",
                border_style="red"
            )
        )

        break


    # ------------------------------
    # RETRIEVE DOCUMENTS
    # ------------------------------

    with console.status(
        "[bold yellow]🔍 Searching the document...[/bold yellow]",
        spinner="dots"
    ):

        docs = retriever.invoke(query)

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )


    # ------------------------------
    # CREATE FINAL PROMPT
    # ------------------------------

    final_prompt = prompt.invoke(
        {
            "context": context,
            "question": query
        }
    )


    # ------------------------------
    # GENERATE RESPONSE
    # ------------------------------

    with console.status(
        "[bold magenta]🤖 AI is thinking...[/bold magenta]",
        spinner="dots"
    ):

        response = llm.invoke(final_prompt)


    # ------------------------------
    # PRINT BEAUTIFUL OUTPUT
    # ------------------------------

    console.print()

    console.print(
        Panel(
            Markdown(response.content),
            title="[bold green]🤖 AI Assistant[/bold green]",
            border_style="green",
            padding=(1, 2)
        )
    )

    console.print(
        Rule(
            "[dim]End of Response[/dim]",
            style="cyan"
        )
    )