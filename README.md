# RAG Question Answering System with LangChain

A Retrieval-Augmented Generation (RAG) system built with LangChain, Streamlit, and Groq API. This application allows users to upload PDF documents and ask questions about them, receiving AI-generated answers with source citations.

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)
![LangChain](https://img.shields.io/badge/langchain-latest-green.svg)

## 🚀 Features

- **PDF Document Upload**: Upload PDF files directly through the web interface
- **Document Processing**: Automatic text extraction and chunking for optimal retrieval
- **Vector Database**: Uses ChromaDB for efficient document storage and retrieval
- **Question Answering**: Powered by Groq's Llama 3.3 70B model for fast, accurate responses
- **Interactive Chat UI**: Streamlit-based chat interface with conversation history
- **Source Citations**: Displays source documents and page numbers for each answer
- **HuggingFace Embeddings**: Uses sentence transformers for document embeddings
- **Upload-Only Mode**: Only uploaded PDFs are used (docs_dir PDFs are ignored)

## 📋 Prerequisites

- Python 3.11 or higher
- Groq API key ([Get one here](https://console.groq.com/))
- Git (for cloning the repository)

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/6_2_langchain_rag.git
cd 6_2_langchain_rag
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: For PDF processing, you may need additional system dependencies:
- **Windows**: Install Poppler from [here](https://github.com/oschwartz10612/poppler-windows/releases)
- **Linux**: `sudo apt-get install poppler-utils`
- **Mac**: `brew install poppler`

### 4. Set Up API Key

**Option 1: Environment Variable (Recommended)**

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Then update `rag_main2.py` to load from environment:

```python
from dotenv import load_dotenv
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
```

**Option 2: Streamlit Secrets (For Streamlit Cloud)**

Add to `.streamlit/secrets.toml` (create the file if it doesn't exist):

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

Then update `rag_main2.py`:

```python
if 'GROQ_API_KEY' in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
else:
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")
```

## 🏃 Running Locally

Start the Streamlit application:

```bash
streamlit run rag_main2.py
```

The application will open in your default web browser at `http://localhost:8501`

## ☁️ Deploying to Streamlit Cloud

### Step 1: Push to GitHub

1. Initialize git repository (if not already done):
```bash
git init
git add .
git commit -m "Initial commit"
```

2. Create a new repository on GitHub and push:
```bash
git remote add origin https://github.com/yourusername/your-repo-name.git
git branch -M main
git push -u origin main
```

### Step 2: Deploy on Streamlit Cloud

1. Go to [Streamlit Cloud](https://streamlit.io/cloud)
2. Sign in with your GitHub account
3. Click "New app"
4. Select your repository and branch
5. Set the main file path to `rag_main2.py`
6. Click "Deploy"

### Step 3: Configure Secrets

In Streamlit Cloud, add your API key as a secret:

1. Go to your app settings
2. Click "Secrets"
3. Add:
```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

### Step 4: Update Code for Streamlit Cloud

Update `rag_main2.py` to use Streamlit secrets and relative paths:

```python
# Update API key loading
if 'GROQ_API_KEY' in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
else:
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")

# Update paths to be relative
VECTOR_DB_PATH = "./vector_db"
DOCS_DIR_PATH = "./docs_dir"
```

## 📁 Project Structure

```
6_2_langchain_rag/
├── rag_main2.py          # Main Streamlit application
├── rag_main.py           # Alternative implementation
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── .gitignore           # Git ignore rules
├── docs_dir/            # Default PDF documents directory (optional, not used)
│   └── *.pdf
├── vector_db/           # ChromaDB vector database (auto-generated, gitignored)
└── sample/              # Sample notebooks and examples
    └── 6.2. RAG with LangChain/
```

## 🔧 Configuration

### Vector Database Path

Update `VECTOR_DB_PATH` in `rag_main2.py`:

```python
VECTOR_DB_PATH = "./vector_db"  # Relative path for Streamlit Cloud
```

### Collection Name

Change the collection name if needed:

```python
COLLECTION_NAME = "document_collection"
```

### Text Chunking

Adjust chunk size and overlap in `rag_main2.py`:

```python
text_splitter = CharacterTextSplitter(
    chunk_size=2000,      # Characters per chunk
    chunk_overlap=500      # Overlap between chunks
)
```

### Retrieval Settings

Modify the number of retrieved documents:

```python
retriever = current_vector_store.as_retriever(
    search_kwargs={
        "k": 4,  # Number of documents to retrieve
        "filter": {"source_type": "uploaded"}
    }
)
```

## 📖 Usage

1. **Start the Application**: Run `streamlit run rag_main2.py`
2. **Upload PDF**: Use the sidebar to upload a PDF file
3. **Process Document**: Click "Process and Add PDF" to add it to the knowledge base
4. **Ask Questions**: Type your question in the chat input at the bottom
5. **View Sources**: Expand "View Sources" to see which documents were used

### Example Questions

- "What is the main topic of this document?"
- "Summarize the key points"
- "What does the document say about [specific topic]?"
- "List the important findings"

## 🔑 API Keys

### Getting a Groq API Key

1. Visit [Groq Console](https://console.groq.com/)
2. Sign up or log in
3. Navigate to API Keys section
4. Create a new API key
5. Copy and store it securely

### Security Best Practices

- ✅ Use environment variables or Streamlit secrets
- ✅ Never commit API keys to Git
- ✅ Rotate keys regularly
- ✅ Use `.gitignore` to exclude `.env` files
- ❌ Don't hardcode keys in production code

## 📦 Dependencies

- `langchain-community`: Community integrations for LangChain
- `langchain-huggingface`: HuggingFace embeddings integration
- `langchain-groq`: Groq LLM integration
- `langchain-classic`: Classic LangChain chains
- `langchain-chroma`: ChromaDB integration
- `chromadb`: Vector database
- `streamlit`: Web application framework
- `sentence-transformers`: For generating embeddings
- `unstructured`: PDF processing
- `nltk`: Natural language processing

See `requirements.txt` for complete list with versions.

## 🐛 Troubleshooting

### ModuleNotFoundError

If you encounter missing module errors:

```bash
pip install -r requirements.txt
```

### Vector Database Not Found

The vector database is created automatically on first run. Make sure you have write permissions in the project directory.

### PDF Processing Errors

**Error: "poppler not found" or similar**

Install Poppler:
- **Windows**: Download from [poppler-windows releases](https://github.com/oschwartz10612/poppler-windows/releases)
- **Linux**: `sudo apt-get install poppler-utils`
- **Mac**: `brew install poppler`

**Error: "Tesseract not found" (for scanned PDFs)**

Install Tesseract OCR:
- **Windows**: [Download installer](https://github.com/UB-Mannheim/tesseract/wiki)
- **Linux**: `sudo apt-get install tesseract-ocr`
- **Mac**: `brew install tesseract`

### API Key Issues

- Verify your Groq API key is valid
- Check if you have sufficient API quota
- Ensure the key is set correctly in environment variables or Streamlit secrets
- Check API key format (should start with `gsk_`)

### Streamlit Cloud Deployment Issues

- Ensure `requirements.txt` includes all dependencies
- Check that the main file path is correct (`rag_main2.py`)
- Verify secrets are configured correctly in Streamlit Cloud
- Check deployment logs for specific errors
- Ensure paths are relative (not absolute) for Streamlit Cloud
- Vector database is ephemeral on Streamlit Cloud (resets on redeploy)

### Empty Results or No Answers

- Ensure PDFs are uploaded and processed successfully
- Check if documents are in the vector database (see sidebar count)
- Verify the PDF contains readable text (not just images)
- Try re-uploading the PDF

## 🔄 How It Works

1. **Document Upload**: User uploads a PDF file through the Streamlit interface
2. **Text Extraction**: PDF is processed using UnstructuredFileLoader to extract text
3. **Chunking**: Text is split into smaller chunks (2000 chars with 500 overlap)
4. **Embedding**: Each chunk is converted to embeddings using HuggingFace models
5. **Storage**: Embeddings are stored in ChromaDB vector database
6. **Query Processing**: User question is converted to embeddings
7. **Retrieval**: Similar document chunks are retrieved from the vector database
8. **Generation**: LLM (Groq Llama 3.3) generates answer based on retrieved context
9. **Response**: Answer and source citations are displayed to the user

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request


