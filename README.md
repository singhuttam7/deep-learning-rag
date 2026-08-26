# 📚 Deep Learning Book RAG

A Retrieval-Augmented Generation (RAG) project that allows users to ask questions about a **Deep Learning book** and receive answers using the relevant information retrieved from the book.

The project uses **Hugging Face embeddings** to convert documents into vector representations, **ChromaDB** as the vector store, and **Mistral AI** to generate answers from the retrieved context.

---

## 🚀 Project Overview

The main goal of this project is to understand and implement the complete workflow of a basic RAG system.

The Deep Learning book is processed, divided into smaller document chunks, converted into embeddings using a Hugging Face embedding model, and stored in ChromaDB.

When a user asks a question, the system:

1. Processes the user's question.
2. Searches the ChromaDB vector store for relevant information.
3. Retrieves the most relevant document chunks.
4. Sends the retrieved context along with the question to Mistral AI.
5. Generates an answer based on the retrieved information.

---

## 🧠 RAG Architecture

```text
                 Deep Learning Book
                         │
                         ▼
                Document Loading
                         │
                         ▼
                  Text Splitting
                         │
                         ▼
             Hugging Face Embeddings
                         │
                         ▼
                    ChromaDB
                  Vector Store
                         │
                         │
                  User Question
                         │
                         ▼
                   Retriever
                         │
                         ▼
              Relevant Book Chunks
                         │
                         ▼
                    Mistral AI
                         │
                         ▼
                   Final Answer
```

---

## 🛠️ Technologies Used

* **Python** — Main programming language
* **LangChain** — RAG application framework
* **Hugging Face** — Embedding model
* **ChromaDB** — Vector database
* **Mistral AI** — Large Language Model for answer generation

---

## 📂 Project Structure

```text
deep-learning-rag/
│
├── document_loaders/
│   ├── ...
│   └── ...
│
├── retrievers/
│   ├── ...
│   └── ...
│
├── vector_store/
│   ├── ...
│   └── ...
│
├── create_database.py
├── loader_with_llm.py
├── main.py
├── RAG_Project_Notes.docx
├── requirements.txt
├── .gitignore
└── README.md
```

### Main Files and Folders

| File / Folder            | Purpose                                                           |
| ------------------------ | ----------------------------------------------------------------- |
| `document_loaders/`      | Contains document loading-related code                            |
| `retrievers/`            | Contains retrieval-related implementations                        |
| `vector_store/`          | Contains vector store-related code                                |
| `create_database.py`     | Creates and prepares the vector database                          |
| `loader_with_llm.py`     | Handles document loading functionality involving the LLM workflow |
| `main.py`                | Main application for asking questions and generating answers      |
| `requirements.txt`       | Python dependencies                                               |
| `RAG_Project_Notes.docx` | Notes and learning material related to the RAG project            |

---

## 🔄 How the RAG System Works

### 1. Document Loading

The Deep Learning book is loaded into the application using document loaders.

The document is converted into a format that can be processed by the RAG pipeline.

### 2. Text Splitting

Large documents are divided into smaller chunks.

This is important because retrieving smaller relevant sections allows the LLM to receive focused context instead of the entire book.

### 3. Embeddings

The document chunks are converted into numerical vector representations using a **Hugging Face embedding model**.

These vectors represent the semantic meaning of the text.

For example:

```text
"Gradient descent is an optimization algorithm."
                    ↓
             Embedding Model
                    ↓
        [0.21, -0.08, 0.73, ...]
```

### 4. ChromaDB

The generated embeddings are stored in **ChromaDB**.

ChromaDB allows the application to search the stored vectors and find document chunks that are semantically similar to the user's question.

### 5. Retrieval

When the user asks a question, the question is also converted into an embedding.

The retriever searches the vector database and returns the most relevant sections of the Deep Learning book.

### 6. Mistral AI

The retrieved information is provided to **Mistral AI** along with the user's question.

Mistral AI then generates the final response using the retrieved context.

---

## 💬 Example

A user can ask a question such as:

```text
What is gradient descent?
```

The RAG system searches the Deep Learning book stored in ChromaDB and retrieves the relevant sections.

The retrieved information is then passed to Mistral AI, which generates the final answer.

```text
User Question
      ↓
Retriever
      ↓
Relevant Deep Learning Content
      ↓
Mistral AI
      ↓
Generated Answer
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/singhuttam7/deep-learning-rag.git
```

Move into the project directory:

```bash
cd deep-learning-rag
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

The project uses the Mistral AI API.

Create a `.env` file in the project directory:

```env
MISTRAL_API_KEY=your_mistral_api_key
```

Replace `your_mistral_api_key` with your actual API key.

### ⚠️ Important

Never upload your `.env` file or API keys to GitHub.

The `.gitignore` file is included to help prevent sensitive files from being committed.

---

## ▶️ Running the Project

First, create the vector database using:

```bash
python create_database.py
```

After the database has been created, run the main application:

```bash
python main.py
```

You can then ask questions related to the Deep Learning book.

---

## 📌 Important Concepts Learned

This project provides practical experience with:

* Retrieval-Augmented Generation (RAG)
* Document loading
* Text splitting
* Text embeddings
* Hugging Face embedding models
* Vector databases
* ChromaDB
* Semantic similarity search
* Document retrieval
* LangChain
* Large Language Models
* Mistral AI
* Context-aware question answering

---

## 🎯 Purpose of the Project

This project was created as a practical implementation for understanding how modern RAG systems work.

Instead of relying only on the pretrained knowledge of an LLM, the system retrieves relevant information from an external knowledge source — in this case, a Deep Learning book — and provides that information to the LLM as context.

The core idea is:

```text
Knowledge Source
      ↓
   Retrieval
      ↓
 Relevant Context
      ↓
      LLM
      ↓
    Answer
```

---

## 🔮 Future Improvements

Possible improvements include:

* Add a Streamlit or web interface
* Support multiple books and documents
* Add conversation history
* Improve chunking strategies
* Experiment with different embedding models
* Compare different retrieval strategies
* Add source references to generated answers
* Add document upload functionality
* Improve prompt engineering

---

## 👨‍💻 Author

**Uttam Singh**

Computer Science Engineering Student

### Project

**Deep Learning Book RAG**

Built using:

**LangChain + Hugging Face + ChromaDB + Mistral AI**

---

## 📄 License

This project is intended primarily for learning and educational purposes.
