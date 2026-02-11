import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import UnstructuredFileLoader, PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
# langchain library has been restructured recently. Use langchain_classic for older imports as mentioned below.
from langchain_classic.chains import RetrievalQA
import streamlit as st

# Load environment variables from .env file
load_dotenv()

# Validate API key is set
if not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") == "gsk_your_real_key_here":
    st.error("⚠️ **API Key Error**: Please set your GROQ_API_KEY in the .env file!")
    st.info("""
    **To fix this:**
    1. Open the `.env` file in your project root
    2. Replace `gsk_your_real_key_here` with your actual Groq API key
    3. Get your API key from: https://console.groq.com/
    4. Restart the Streamlit app
    """)
    st.stop()

# Disable graphics/display for unstructured library to avoid libGL errors
os.environ["DISPLAY"] = ""
os.environ["QT_QPA_PLATFORM"] = "offscreen"

# --------------------
# CONFIG
# --------------------
VECTOR_DB_PATH = "D:/wamp64/www/6_2_langchain_rag/vector_db"
DOCS_DIR_PATH = "D:/wamp64/www/6_2_langchain_rag/docs_dir"
COLLECTION_NAME = "document_collection"

# --------------------
# LOAD EMBEDDINGS
# --------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings()

embedding = load_embeddings()

# --------------------
# LOAD LLM
# --------------------
@st.cache_resource
def load_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "gsk_your_real_key_here":
        st.error("⚠️ **API Key Error**: GROQ_API_KEY is not set or is invalid!")
        st.stop()
    
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        groq_api_key=api_key,  # Explicitly pass API key
    )

llm = load_llm()

# --------------------
# TEXT SPLITTER
# --------------------
text_splitter = CharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=500
)

# --------------------
# INITIALIZE VECTOR DB (EMPTY - NO AUTO-LOADING)
# --------------------
def initialize_vector_db():
    """Initialize empty vector database - only uploaded PDFs will be used"""
    vector_db_path = Path(VECTOR_DB_PATH)
    
    # Check if vector DB exists
    if vector_db_path.exists():
        try:
            existing_store = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=embedding,
                persist_directory=VECTOR_DB_PATH
            )
            # Remove any old docs_dir PDFs (source_type="default")
            try:
                # Get all documents and filter out default ones
                all_docs = existing_store.get()
                if all_docs and 'metadatas' in all_docs and all_docs['metadatas']:
                    ids_to_delete = []
                    for idx, metadata in enumerate(all_docs['metadatas']):
                        if metadata and metadata.get('source_type') == 'default':
                            ids_to_delete.append(all_docs['ids'][idx])
                    
                    if ids_to_delete:
                        existing_store.delete(ids=ids_to_delete)
            except Exception as e:
                # If deletion fails, continue anyway
                pass
            
            return existing_store
        except Exception as e:
            pass
    
    # Create empty vector store
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=VECTOR_DB_PATH
    )
    return vector_store

# --------------------
# LOAD VECTOR DB
# --------------------
@st.cache_resource
def get_vector_store():
    return initialize_vector_db()

vector_store = get_vector_store()

# --------------------
# FUNCTION: PROCESS AND ADD PDF
# --------------------
def process_and_add_pdf(uploaded_file, clear_existing=False):
    """Process uploaded PDF and add to vector database. Optionally clear existing docs_dir PDFs."""
    try:
        # Get fresh vector store reference
        current_vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embedding,
            persist_directory=VECTOR_DB_PATH
        )
        
        # Clear old docs_dir PDFs if requested
        if clear_existing:
            try:
                all_docs = current_vector_store.get()
                if all_docs and 'metadatas' in all_docs and all_docs['metadatas']:
                    ids_to_delete = []
                    for idx, metadata in enumerate(all_docs['metadatas']):
                        if metadata and metadata.get('source_type') == 'default':
                            ids_to_delete.append(all_docs['ids'][idx])
                    
                    if ids_to_delete:
                        current_vector_store.delete(ids=ids_to_delete)
            except Exception as e:
                pass
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        # Load PDF - Try PyPDFLoader first (more reliable, no graphics dependencies)
        # Fallback to UnstructuredFileLoader if needed
        try:
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()
        except Exception as e:
            # Fallback to UnstructuredFileLoader if PyPDFLoader fails
            st.warning(f"PyPDFLoader failed, trying UnstructuredFileLoader: {str(e)}")
            loader = UnstructuredFileLoader(tmp_path)
            documents = loader.load()
        
        # Add metadata
        for doc in documents:
            doc.metadata["source"] = uploaded_file.name
            doc.metadata["source_type"] = "uploaded"
        
        # Split into chunks
        text_chunks = text_splitter.split_documents(documents)
        
        # Add to vector store
        current_vector_store.add_documents(text_chunks)
        
        # Clean up temp file
        os.unlink(tmp_path)
        
        return True, len(text_chunks)
    except Exception as e:
        return False, str(e)

# --------------------
# CREATE RETRIEVER (ONLY UPLOADED PDFs)
# --------------------
def get_retriever():
    # Get fresh vector store reference to ensure latest documents
    current_vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding,
        persist_directory=VECTOR_DB_PATH
    )
    # Filter to only search uploaded PDFs (exclude docs_dir PDFs)
    return current_vector_store.as_retriever(
        search_kwargs={
            "k": 4,
            "filter": {"source_type": "uploaded"}  # Only search uploaded PDFs
        }
    )

# --------------------
# CREATE QA CHAIN
# --------------------
def get_qa_chain():
    retriever = get_retriever()
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

# --------------------
# FUNCTION: ASK QUESTION
# --------------------
def ask_question(query: str):
    # Create fresh QA chain with current retriever (includes latest documents)
    qa_chain = get_qa_chain()
    response = qa_chain.invoke({"query": query})

    return {
        "answer": response["result"],
        "sources": [doc.metadata for doc in response["source_documents"]]
    }

if __name__ == "__main__":
    st.title("RAG Question Answering System")
    st.markdown("Ask questions about your uploaded PDF documents.")
    
    # Sidebar for PDF upload
    with st.sidebar:
        st.header("📄 Document Management")
        
        # Show current document count (only uploaded PDFs)
        try:
            # Get fresh vector store reference for accurate count
            current_vector_store = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=embedding,
                persist_directory=VECTOR_DB_PATH
            )
            # Count only uploaded documents
            try:
                all_docs = current_vector_store.get()
                uploaded_count = 0
                if all_docs and 'metadatas' in all_docs and all_docs['metadatas']:
                    for metadata in all_docs['metadatas']:
                        if metadata and metadata.get('source_type') == 'uploaded':
                            uploaded_count += 1
                st.info(f"**Uploaded PDFs:** {uploaded_count} chunks")
            except:
                doc_count = current_vector_store._collection.count()
                st.info(f"**Documents in database:** {doc_count} chunks")
        except Exception as e:
            st.info("**Documents in database:** 0 chunks")
        
        st.divider()
        
        # PDF Upload Section
        st.subheader("Upload PDF")
        st.caption("Upload PDFs to ask questions. Old docs_dir PDFs are automatically ignored.")
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=['pdf'],
            help="Upload a PDF file to add it to the knowledge base"
        )
        
        if uploaded_file is not None:
            clear_old = st.checkbox("Clear old docs_dir PDFs (if any)", value=True, 
                                   help="Remove any old PDFs from docs_dir when uploading new PDF")
            
            if st.button("Process and Add PDF", type="primary"):
                with st.spinner("Processing PDF..."):
                    success, result = process_and_add_pdf(uploaded_file, clear_existing=clear_old)
                    
                    if success:
                        st.success(f"✅ Successfully added PDF! Created {result} text chunks.")
                        # Refresh the page to show updated document count
                        st.rerun()
                    else:
                        st.error(f"❌ Error processing PDF: {result}")
        
        st.divider()
        
        # Information section
        st.subheader("ℹ️ Information")
        st.markdown("""
        **Uploaded Documents Only:**
        - Only uploaded PDFs are used for answering questions
        - PDFs from `docs_dir` are ignored
        
        **How it works:**
        - Upload PDFs to add them to the knowledge base
        - Each PDF is split into chunks for better retrieval
        - Ask questions about your uploaded documents
        
        **Note:**
        - Old docs_dir PDFs are automatically removed when uploading
        - Questions are answered based only on uploaded PDFs
        """)
    
    # Initialize session state for chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    # Chat input
    query = st.chat_input("Ask a question about your documents")
    
    if query:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": query})
        
        # Display user message
        with st.chat_message("user"):
            st.write(query)
        
        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = ask_question(query)
                    answer = result["answer"]
                    st.write(answer)
                    
                    # Display sources if available
                    if result.get("sources"):
                        with st.expander("📚 View Sources"):
                            for i, source in enumerate(result["sources"], 1):
                                source_name = source.get("source", "Unknown")
                                source_type = source.get("source_type", "unknown")
                                st.markdown(f"**Source {i}:** {source_name} ({source_type})")
                                if "page" in source:
                                    st.caption(f"Page: {source['page']}")
                except Exception as e:
                    st.error(f"Error generating answer: {str(e)}")
                    answer = f"Sorry, I encountered an error: {str(e)}"
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": answer})