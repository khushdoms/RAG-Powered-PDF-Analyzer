# RAG-Powered PDF Analyzer

A practical **Retrieval-Augmented Generation (RAG)** application built with **Python, LangChain, Streamlit, Hugging Face Embeddings, ChromaDB, and Groq**.

The application allows users to upload PDF documents, process them into a searchable knowledge base, and ask questions about their content using an LLM.

Instead of sending the entire PDF to an LLM, the application uses a RAG pipeline to retrieve the most relevant sections of the document and provide them as context to the language model.

---

## 🚀 Features

* 📄 Upload PDF documents through the Streamlit interface
* 🔎 Extract text from PDF documents
* ✂️ Split documents into smaller chunks
* 🧠 Generate vector embeddings using Hugging Face
* 🗄️ Store embeddings in ChromaDB
* 🔍 Retrieve relevant document chunks for each question
* 🤖 Generate answers using a Groq-hosted LLM
* 💬 Interactive Streamlit chat interface
* 📚 Display source documents and page information
* 🔄 Support uploaded PDF documents
* 💾 Persist the local vector database
* 🔐 Keep API credentials outside the source code using environment variables

---

# 🧠 What is RAG?

**RAG (Retrieval-Augmented Generation)** combines information retrieval with generative AI.

Instead of asking an LLM to answer a question using only its pre-trained knowledge, RAG first searches a private knowledge base for relevant information and then provides that information to the LLM as context.

### Traditional LLM

```text
User Question
      │
      ▼
     LLM
      │
      ▼
   Answer
```

### RAG

```text
                    ┌──────────────────┐
                    │   PDF Document   │
                    └────────┬─────────┘
                             │
                             ▼
                       Text Extraction
                             │
                             ▼
                       Text Chunking
                             │
                             ▼
                     Generate Embeddings
                             │
                             ▼
                        ChromaDB
                             │
                             │
User Question ───────────────┘
      │
      ▼
Generate Query Embedding
      │
      ▼
Similarity Search
      │
      ▼
Relevant Document Chunks
      │
      ▼
       LLM
      │
      ▼
Context-Aware Answer
```

---

# 🔄 How This Project Works

The application follows these steps:

### 1. Upload PDF

The user uploads a PDF through the Streamlit interface.

### 2. Extract Text

The application extracts readable text from the PDF.

### 3. Split Text into Chunks

Large documents are divided into smaller chunks so they can be efficiently embedded and retrieved.

The current configuration uses:

```python
chunk_size = 2000
chunk_overlap = 500
```

### 4. Generate Embeddings

Each text chunk is converted into a numerical vector using a Hugging Face embedding model.

These vectors represent the semantic meaning of the text.

### 5. Store in ChromaDB

The generated embeddings, document content, and metadata are stored in ChromaDB.

### 6. Ask a Question

The user enters a question about the uploaded document.

### 7. Retrieve Relevant Content

The question is converted into an embedding and compared with vectors stored in ChromaDB.

The most relevant document chunks are retrieved.

### 8. Generate the Answer

The retrieved chunks are provided to the Groq LLM as context.

The LLM generates an answer based on the retrieved information.

### 9. Display Sources

The application displays source information associated with the retrieved content.

---

# 🏗️ Architecture

```text
┌─────────────────────┐
│       User          │
└──────────┬──────────┘
           │
           │ Upload PDF
           ▼
┌─────────────────────┐
│    Streamlit UI     │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  PDF Text Extraction│
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│    Text Chunking    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ HuggingFace         │
│ Embeddings          │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│      ChromaDB       │
│   Vector Database   │
└──────────┬──────────┘
           │
           │ Similarity Search
           │
User ──────┘
Question
           │
           ▼
┌─────────────────────┐
│  Relevant Chunks    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│      Groq LLM       │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│       Answer        │
│    + Source Info    │
└─────────────────────┘
```

---

# 🛠️ Tech Stack

| Technology   | Purpose                              |
| ------------ | ------------------------------------ |
| Python       | Application development              |
| Streamlit    | Web interface                        |
| LangChain    | RAG pipeline and document processing |
| Hugging Face | Text embeddings                      |
| ChromaDB     | Vector database                      |
| Groq         | LLM inference                        |
| Unstructured | PDF document processing              |
| PyPDF        | PDF handling                         |
| NLTK         | Natural language processing          |

---

# 📁 Project Structure

```text
RAG-Powered-PDF-Analyzer/
│
├── rag_main.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
│
├── docs_dir/
│   └── sample.pdf
│
├── vector_db/
│   └── ...
│
└── sample/
    └── ...
```

### Important files

#### `rag_main.py`

Main Streamlit application containing the complete RAG workflow.

#### `requirements.txt`

Contains the Python dependencies required by the project.

#### `docs_dir/`

Optional directory for local PDF documents.

#### `vector_db/`

Local ChromaDB storage generated by the application.

> `vector_db/` should normally be excluded from Git because it contains generated local data.

---

# 📋 Prerequisites

Before running the project, make sure you have:

* Python **3.11 or higher**
* Git
* A Groq API key
* Internet access for downloading embedding models and communicating with the Groq API

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone https://github.com/khushdoms/RAG-Powered-PDF-Analyzer.git
```

Move into the project directory:

```bash
cd RAG-Powered-PDF-Analyzer
```

---

## 2. Create a Virtual Environment

### Windows

```powershell
python -m venv venv
```

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

---

# 🔑 Configure Groq API Key

The application requires a Groq API key.

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Never commit your `.env` file to GitHub.

Make sure `.gitignore` contains:

```text
.env
venv/
__pycache__/
vector_db/
```

---

# ▶️ Run the Application

After activating the virtual environment, run:

```bash
python -m streamlit run rag_main.py
```

Streamlit will start the application locally.

Open the URL displayed in the terminal, normally:

```text
http://localhost:8501
```

---

# 📄 Using the Application

### Step 1 — Start the Application

Run:

```bash
python -m streamlit run rag_main.py
```

### Step 2 — Upload a PDF

Use the file uploader in the Streamlit sidebar to select a PDF.

### Step 3 — Process the PDF

Click the button to process and add the document to the knowledge base.

The application will:

1. Extract text
2. Split the text into chunks
3. Generate embeddings
4. Store the embeddings in ChromaDB

### Step 4 — Ask Questions

Once processing is complete, enter questions about the document in the chat interface.

### Step 5 — Review Sources

The application provides source information for the generated answer.

---

# 💬 Example Questions

You can ask questions such as:

```text
What is the main topic of this document?
```

```text
Summarize the key points of the document.
```

```text
What are the important findings?
```

```text
Explain the methodology used in this document.
```

```text
What does the document say about [specific topic]?
```

For better results, ask questions that are directly related to the uploaded document.

---

# 🧩 RAG Components

## 1. Document Loader

PDF documents are loaded and converted into text that can be processed by the RAG pipeline.

## 2. Text Splitter

Documents are divided into smaller chunks.

Current configuration:

```text
Chunk Size:    2000
Chunk Overlap: 500
```

Chunking allows large documents to be processed efficiently.

## 3. Embedding Model

Hugging Face embeddings convert text into numerical vectors.

Conceptually:

```text
Text
 │
 ▼
Embedding Model
 │
 ▼
[0.12, -0.43, 0.87, ...]
```

Semantically similar text produces vectors that are closer together.

## 4. Vector Database

ChromaDB stores document embeddings and metadata.

It allows the application to perform similarity searches.

## 5. Retriever

When the user asks a question, the retriever searches ChromaDB for the most relevant document chunks.

The retrieved chunks are then provided to the LLM as context.

## 6. LLM

The Groq-hosted language model receives:

* User question
* Retrieved document context

It then generates the final answer.

---

# 🔧 Configuration

Several RAG parameters can be customized in `rag_main.py`.

### Chunk Size

```python
chunk_size = 2000
```

Controls the amount of text contained in each chunk.

### Chunk Overlap

```python
chunk_overlap = 500
```

Controls how much content is shared between consecutive chunks.

### Number of Retrieved Documents

If configured in the retriever:

```python
k = 4
```

controls how many relevant chunks are retrieved for each question.

Changing these values can affect retrieval quality, context size, and performance.

---

# 🐛 Troubleshooting

## `streamlit` command not found

If PowerShell shows:

```text
streamlit : The term 'streamlit' is not recognized...
```

Make sure your virtual environment is activated.

You can run Streamlit using:

```powershell
python -m streamlit run rag_main.py
```

If Streamlit is not installed:

```powershell
python -m pip install streamlit
```

---

## `ModuleNotFoundError`

Install all project dependencies:

```bash
python -m pip install -r requirements.txt
```

---

## Groq `model_not_found` Error

If Groq returns:

```text
model_not_found
```

check the model configured in `rag_main.py`.

Groq model availability can change over time. Make sure the configured model is currently available to your account.

---

## Groq API Key Error

Verify that `.env` contains:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Also verify:

* The API key is valid
* `.env` is located in the project root
* Environment variables are loaded correctly
* The API key has not expired or been revoked

---

## PDF Processing Error

Some PDF processing features may require additional system dependencies.

If you encounter errors related to PDF parsing, Poppler, or OCR, install the required dependency for your operating system.

For scanned/image-based PDFs, OCR software such as Tesseract may also be required.

---

## Vector Database Issues

If the local vector database becomes corrupted or you want to rebuild the knowledge base:

1. Stop the Streamlit application.
2. Remove the `vector_db` directory.
3. Restart the application.
4. Upload and process the PDF again.

> Deleting `vector_db` removes the locally stored embeddings.

---

# 🔐 Security

Never commit API keys to GitHub.

Do **not** hard-code your API key:

```python
GROQ_API_KEY = "gsk_xxxxxxxxx"
```

Instead, use an environment variable:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Make sure `.env` is included in `.gitignore`.

---

# 🚧 Limitations

This project is primarily intended as a practical learning project demonstrating RAG concepts.

Current limitations may include:

* PDF extraction quality depends on the document
* Scanned PDFs may require OCR
* Retrieval quality depends on chunking and embedding configuration
* Local ChromaDB is intended for development and learning rather than large-scale production workloads
* LLM responses depend on the quality of retrieved context
* LLM model availability can change over time

---

# 🔮 Future Improvements

Possible improvements include:

* [ ] Improve document chunking strategies
* [ ] Add configurable embedding models
* [ ] Add configurable LLM models
* [ ] Add hybrid search
* [ ] Add reranking
* [ ] Add conversation memory
* [ ] Add document management
* [ ] Add metadata filtering
* [ ] Improve source citation display
* [ ] Add OCR support for scanned PDFs
* [ ] Add RAG evaluation metrics
* [ ] Add authentication
* [ ] Deploy the application to the cloud
* [ ] Replace local ChromaDB with a production vector database

---

# 🎯 Learning Objectives

This project demonstrates the core concepts required to understand and build a RAG application:

* What RAG is
* Document ingestion
* PDF text extraction
* Text chunking
* Embeddings
* Vector databases
* Similarity search
* Retrieval
* Context construction
* LLM generation
* Source attribution
* Building AI applications with Streamlit
* Integrating LangChain with an LLM provider

---

# 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

### 1. Fork or clone the repository

```bash
git clone https://github.com/khushdoms/RAG-Powered-PDF-Analyzer.git
```

### 2. Create a feature branch

```bash
git checkout -b feature/my-improvement
```

### 3. Make your changes

Update the project and test your changes locally.

### 4. Commit your changes

```bash
git add .
git commit -m "Add my improvement"
```

### 5. Push your branch

```bash
git push origin feature/my-improvement
```

Then open a Pull Request.

---

# 👨‍💻 Author

**Kaushik Domadiya**

Senior WordPress Engineer | Python | AWS | Generative AI | RAG

GitHub:

https://github.com/khushdoms

---

# ⭐ Support the Project

If you find this project useful for learning RAG and Generative AI:

* ⭐ Star the repository
* 🍴 Fork the repository
* 🐛 Report issues
* 💡 Suggest improvements
* 📢 Share the project with others learning RAG

---

## 📌 Repository

https://github.com/khushdoms/RAG-Powered-PDF-Analyzer
