# Import necessary libraries

from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import nltk

######## For MAC OS ########
    # import ssl
    
    # try:
    #     _create_unverified_https_context = ssl._create_unverified_context
    # except AttributeError:
    #     pass
    # else:
    #     ssl._create_default_https_context = _create_unverified_https_context
######## For MAC OS ########

nltk.download("punkt_tab")

### 

# install poppier
# https://github.com/oschwartz10612/poppler-windows/releases
# Download and copy in poppler
# C:\poppler\Library\bin
 
# tesseract installer
# https://github.com/UB-Mannheim/tesseract/wiki
# C:\Users\MihirTailor\AppData\Local\Programs\Tesseract-OCR
###

# Configuration 
docs_dir_path = "D:/wamp64/www/6_2_langchain_rag/docs_dir"
vector_db_path = "D:/wamp64/www/6_2_langchain_rag/vector_db"
collection_name  = "document_collection"

# Loading Embedding model 
embedding = HuggingFaceEmbeddings()

# Loading directory 
loader = DirectoryLoader(
    path=docs_dir_path, 
    glob="./*pdf", 
    loader_cls=UnstructuredFileLoader
)

documents = loader.load()


text_splitter = CharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=500
)

#splitting text into smaller chunks 

text_chunks = text_splitter.split_documents(documents) 

vector_store = Chroma.from_documents(
    documents=text_chunks,
    embedding=embedding,
    persist_directory=vector_db_path
    collection_name=collection_name
)

