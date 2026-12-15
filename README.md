# PDF-Based Resume Question Answering System (RAG)

A Retrieval-Augmented Generation (RAG) application that allows users to extract information and answer questions from a PDF document using semantic search and Google's Gemini 2.5 Flash LLM.

The application processes a PDF resume, splits its content into smaller chunks, generates embeddings using Hugging Face, stores them in an in-memory Qdrant vector database, and retrieves relevant information to generate context-aware responses.

## 🚀 Features

- **PDF Document Loading:** Extracts text from PDF documents using `PyPDFLoader`.
- **Text Splitting:** Divides extracted content into manageable chunks using `RecursiveCharacterTextSplitter`.
- **Text Embeddings:** Generates semantic embeddings using the `BAAI/bge-small-en-v1.5` model.
- **Vector Database:** Stores and manages document embeddings using Qdrant.
- **Semantic Search:** Retrieves the top 3 most relevant document chunks based on the user's query.
- **LLM Integration:** Uses Google's Gemini 2.5 Flash to generate responses.
- **Context-Aware Answers:** Ensures responses are generated strictly using the retrieved document context.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG pipeline orchestration |
| PyPDFLoader | PDF document loading |
| RecursiveCharacterTextSplitter | Text chunking |
| Hugging Face | Text embedding generation |
| BAAI/bge-small-en-v1.5 | Embedding model |
| Qdrant | Vector database |
| Google Gemini 2.5 Flash | LLM for answer generation |
| python-dotenv | Environment variable management |

## ⚙️ RAG Architecture

The application follows a basic Retrieval-Augmented Generation workflow.

### 1. Document Ingestion

- Load the PDF resume using `PyPDFLoader`.
- Extract text from the document.
- Split the extracted text into chunks.
- Generate vector embeddings using Hugging Face.
- Store embeddings in an in-memory Qdrant vector database.

### 2. Information Retrieval

- Convert the user's query into an embedding.
- Perform similarity search against stored document embeddings.
- Retrieve the top 3 relevant chunks.

### 3. Response Generation

- Pass retrieved chunks as context to the Gemini 2.5 Flash model.
- Use a custom prompt to restrict answers to the provided context.
- Generate and display the final response.

### RAG Workflow

```text
          PDF Resume
               |
               v
         PyPDFLoader
               |
               v
        Text Extraction
               |
               v
     Recursive Text Splitter
               |
               v
       Document Chunks
               |
               v
      Hugging Face Embeddings
               |
               v
        Qdrant Vector Store
               |
               |
         User Question
               |
               v
        Semantic Retrieval
               |
               v
       Top 3 Relevant Chunks
               |
               v
       Gemini 2.5 Flash LLM
               |
               v
        Contextual Answer
```


## 📦 Installation

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd PDF-RAG
```

### 2. Create a Virtual Environment

Using `uv`:

```bash
uv venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
uv add langchain langchain-community langchain-text-splitters langchain-huggingface langchain-qdrant langchain-google-genai qdrant-client pypdf python-dotenv sentence-transformers
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_google_api_key
```

Get your Google API key from [Google AI Studio](https://aistudio.google.com/apikey).

### 5. Add Your PDF

Place your PDF document inside the `data/` directory.

Update the PDF path in `main.py` if necessary:

```python
loader = PyPDFLoader("data/Ayush_Kumar_Singh_Resume.pdf")
```

## ▶️ Usage

Run the application:

```bash
uv run main.py
```

The application will process the PDF, generate embeddings, retrieve relevant document chunks, and generate an answer using Gemini.

### Example Query

```python
response = rag_chain.invoke(
    "What projects and technical skills are listed in the resume?"
)

print(response)
```

### Example Output

The system retrieves relevant information from the resume and generates an answer containing the projects and technical skills mentioned in the document.

*Note: The actual response depends on the contents of the PDF.*

## 🔧 Configuration

You can customize the RAG pipeline using the following parameters:

| Parameter | Current Value | Description |
|---|---|---|
| chunk_size | 1000 | Maximum characters per chunk |
| chunk_overlap | 200 | Overlapping characters between chunks |
| Embedding Model | BAAI/bge-small-en-v1.5 | Converts text into vector embeddings |
| Vector Database | Qdrant | Stores document embeddings |
| Search Type | similarity | Retrieves semantically similar chunks |
| k | 3 | Number of relevant chunks retrieved |
| LLM | gemini-2.5-flash | Generates final responses |
| Temperature | 0.2 | Controls response randomness |

## 🔮 Future Improvements

- Support multiple PDF documents.
- Implement persistent Qdrant storage instead of in-memory storage.
- Build an interactive interface using Streamlit or Gradio.
- Add conversational memory for follow-up questions.
- Implement hybrid search using BM25 and vector similarity.
- Add source document citations to generated answers.
- Improve retrieval accuracy through reranking.

## 👨‍💻 Author

**Ayush Kumar Singh**

- GitHub: [ayush143](https://github.com/ayush143)

---

⭐ If you find this project useful, consider giving the repository a star!
