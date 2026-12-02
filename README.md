
# Campus Knowledge Assistant

### AI-Powered College Information Chatbot Using Retrieval-Augmented Generation (RAG)

## 1. Project Overview

The **Campus Knowledge Assistant** is an AI-powered chatbot designed to provide students with quick and accurate information about college-related queries.

The application uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from college PDF documents and generate meaningful answers using a Large Language Model (LLM).

Students can ask questions related to admission procedures, available courses, fee structures, and other college information contained in the uploaded PDF document.

The system retrieves relevant text from the document using semantic similarity search and generates responses through the Groq API.

The application is developed using Python and Streamlit, providing a simple, interactive, and user-friendly interface.

## 2. Project Objectives

The main objectives of the Campus Knowledge Assistant are:

- To develop an AI-powered chatbot for answering college-related queries.
- To provide quick access to college information.
- To implement Retrieval-Augmented Generation (RAG).
- To extract and process information from PDF documents.
- To convert text into numerical embeddings for semantic search.
- To store document embeddings using ChromaDB.
- To retrieve the most relevant information based on user questions.
- To generate context-based responses using Groq LLM.
- To reduce manual searching through lengthy college documents.
- To improve the accessibility of institutional information.

## 3. Key Features

### 3.1 PDF Document Upload
- Upload college information in PDF format.
- Supports PDF document processing.
- Automatically processes the uploaded document.

### 3.2 Automatic Text Extraction
- Extracts text from PDF documents using PyPDFLoader.
- Identifies individual document pages.
- Prepares extracted content for further processing.

### 3.3 Text Chunking
- Divides large documents into smaller text chunks.
- Uses RecursiveCharacterTextSplitter.
- Configures a chunk size of 1000 characters and an overlap of 200 characters.

### 3.4 Semantic Search
- Converts text chunks into vector embeddings.
- Uses Hugging Face sentence-transformer embeddings.
- Retrieves relevant information using similarity search.

### 3.5 AI-Powered Responses
- Uses the Groq API with the openai/gpt-oss-20b model.
- Generates responses based on retrieved document content.
- Provides clear and structured answers.

### 3.6 Chat Interface
- Interactive chat interface built with Streamlit.
- Displays user questions and AI responses.
- Maintains conversation history during the session.
- Supports follow-up questions.

### 3.7 Source Information
- Displays the source page of the retrieved answer.
- Shows the best matching passage.
- Provides an expandable section containing the top three retrieved passages.

### 3.8 Additional Features
- Suggested questions for students.
- Adjustable response temperature.
- Option to show or hide sources.
- Clear chat functionality.
- Dark-themed user interface.
- Displays document pages, chunks, and Top-K information.

## 4. Technology Stack

The project uses the following technologies and libraries:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| LangChain | RAG workflow and LLM integration |
| Groq API | Large Language Model integration |
| GPT-OSS-20B | Response generation model |
| Hugging Face | Text embedding generation |
| Sentence Transformers | Semantic text embeddings |
| ChromaDB | Vector database |
| PyPDFLoader | PDF text extraction |
| RecursiveCharacterTextSplitter | Text chunking |
| python-dotenv | Environment variable management |
| hashlib | PDF file hash generation |

### Models Used

**LLM Model:**
`openai/gpt-oss-20b`

Used for generating natural-language answers based on retrieved document context.

**Embedding Model:**
`sentence-transformers/all-MiniLM-L6-v2`

Used for converting text into vector representations to support semantic similarity search.

## 5. Project Architecture and RAG Pipeline

The Campus Knowledge Assistant follows a Retrieval-Augmented Generation architecture.

RAG combines information retrieval with Large Language Model generation. Instead of depending only on the model's existing knowledge, the system retrieves relevant information from the uploaded college PDF before generating an answer.

### 5.1 RAG Pipeline

The project follows these steps:

**Step 1: PDF Upload**

The user uploads a college information PDF through the Streamlit sidebar. Alternatively, the application can load a default file named `college info.pdf`.

**Step 2: Text Extraction**

PyPDFLoader extracts text from the uploaded PDF and identifies individual pages.

**Step 3: Text Chunking**

RecursiveCharacterTextSplitter divides the extracted text into smaller chunks.

- Chunk Size: 1000 characters
- Chunk Overlap: 200 characters

**Step 4: Embedding Generation**

Hugging Face's sentence-transformer model converts each text chunk into a numerical vector representation.

**Step 5: Vector Database Storage**

ChromaDB stores the generated embeddings along with their corresponding document content and metadata.

**Step 6: User Query**

The user enters a question through the chatbot interface.

**Step 7: Similarity Search**

The user's question is compared with the stored document embeddings. The system retrieves the three most relevant passages.

**Step 8: Context Preparation**

The retrieved passages are arranged according to relevance and passed to the language model along with recent conversation history.

**Step 9: Answer Generation**

Groq's GPT-OSS-20B model generates a response using the retrieved context.

**Step 10: Response Display**

The generated answer is displayed in the Streamlit chat interface along with relevant source-page information.

### 5.2 RAG Architecture Diagram

```text
        College Information PDF
                  |
                  v
           PDF Text Extraction
              (PyPDFLoader)
                  |
                  v
             Text Chunking
    (RecursiveCharacterTextSplitter)
                  |
                  v
          Embedding Generation
      (Hugging Face Embeddings)
                  |
                  v
           ChromaDB Storage
                  |
                  |
       User Enters a Question
                  |
                  v
          Semantic Similarity
               Search
                  |
                  v
          Retrieve Top 3
          Relevant Passages
                  |
                  v
          Context Preparation
                  |
                  v
             Groq LLM
           (GPT-OSS-20B)
                  |
                  v
          Answer Generation
                  |
                  v
         Streamlit Chat UI
                  |
                  v
           Final Response
```

## 6. Project Folder Structure

The recommended project structure is:

```text
Campus-Knowledge-Assistant/
│
├── campus_knowledge_assistant.py
│
├── college info.pdf
│
├── requirements.txt
│
├── README.md
│
├── .env
│
├── .env.example
│
└── .gitignore
```

### File Description

- **campus_knowledge_assistant.py:** Main Python application containing the Streamlit interface and RAG implementation.
- **college info.pdf:** Default college information document used by the application.
- **requirements.txt:** Contains the Python dependencies required to run the project.
- **README.md:** Provides project documentation and setup instructions.
- **.env:** Stores the Groq API key securely on the local machine.
- **.env.example:** Provides an example of the required environment variable.
- **.gitignore:** Prevents sensitive and unnecessary files from being uploaded to GitHub.

## 7. Installation and Setup

Follow these steps to install and configure the project.

### Step 1: Install Python

Download and install Python from:

https://www.python.org/downloads/

Verify the installation:

```bash
python --version
```

### Step 2: Create a Project Folder

Create a folder named:

```text
Campus-Knowledge-Assistant
```

Open the folder in Visual Studio Code.

### Step 3: Create a Virtual Environment

Open the VS Code terminal and execute:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Required Libraries

Create a `requirements.txt` file containing the required dependencies.

```text
streamlit
python-dotenv
langchain-groq
langchain-community
langchain-text-splitters
langchain-huggingface
langchain-chroma
langchain-core
sentence-transformers
chromadb
pypdf
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Step 5: Add the Project Files

Place the following files inside the project folder:

- campus_knowledge_assistant.py
- college info.pdf
- requirements.txt

## 8. Groq API Key Configuration

The project uses the Groq API to connect with the GPT-OSS-20B language model.

### Step 1: Create a Groq Account

Visit:

https://console.groq.com/

Create an account and generate an API key.

### Step 2: Create a .env File

Create a file named `.env` in the root project directory.

Add the following configuration:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace the placeholder with your actual API key.

### Step 3: Load the API Key

The application uses python-dotenv:

```python
from dotenv import load_dotenv
import os

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
```

The application also allows the user to enter an API key directly through the password-protected sidebar input.

### Step 4: Protect the API Key

Never upload your actual `.env` file or API key to GitHub.

Add the following entries to `.gitignore`:

```text
.env
venv/
__pycache__/
*.pyc
```

## 9. How to Run the Project

After completing the installation and configuration, follow these steps.

**Step 1:** Open the project folder in Visual Studio Code.

**Step 2:** Activate the virtual environment.

```bash
venv\Scripts\activate
```

**Step 3:** Ensure that the Groq API key is configured.

**Step 4:** Make sure the college PDF is available in the project folder or upload it through the application.

**Step 5:** Run the Streamlit application:

```bash
streamlit run campus_knowledge_assistant.py
```

**Step 6:** Open the local application URL displayed in the terminal.

The Campus Knowledge Assistant interface will appear in your web browser.

## 10. How to Use the Application

Follow these steps to interact with the chatbot.

1. Launch the application using Streamlit.
2. Open the sidebar.
3. Configure the Groq API key if it is not already loaded from the environment.
4. Upload the college information PDF or use the default PDF.
5. Wait until the application processes the document.
6. Check the document statistics, including pages, chunks, and Top-K.
7. Select one of the suggested questions or type your own question.
8. Wait while the application searches the document.
9. View the AI-generated response.
10. Check the source page and retrieved passages if source visibility is enabled.
11. Continue asking follow-up questions.
12. Use the Clear Chat button to reset the conversation.

### Example Questions

- What is the admission process?
- What courses does the college offer?
- What is the fee structure?
- What information is available about college facilities?
- Can you explain the admission requirements?

The chatbot answers using the information available in the uploaded document.

## 11. Advantages and Limitations

### Advantages

1. **Quick Information Access:** Students can retrieve college information without manually searching lengthy PDF documents.
2. **Easy to Use:** Streamlit provides a simple and interactive interface.
3. **Context-Based Answers:** RAG helps generate answers using retrieved document information.
4. **Semantic Search:** Embeddings allow the system to identify relevant content based on meaning rather than exact keyword matching.
5. **Source Transparency:** Users can check the page associated with the best retrieved passage.
6. **Flexible Document Input:** Users can upload different college PDF documents.
7. **Conversation History:** The chatbot supports follow-up questions within the current session.
8. **Cost-Conscious Model Integration:** Groq provides access to supported language models through its API.

### Limitations

1. **PDF Dependency:** Answer quality depends on the content and readability of the uploaded PDF.
2. **Internet Requirement:** Groq API access requires an internet connection.
3. **API Dependency:** Response generation depends on the availability and limits of the Groq service.
4. **Limited Document Format:** The current implementation supports PDF files only.
5. **Retrieval Limit:** The application retrieves only the top three passages for each question.
6. **No User Authentication:** The application does not currently include a login or user-management system.
7. **Session-Based History:** Conversation history is maintained in Streamlit session state and is not permanently stored.
8. **Possible Retrieval Errors:** The system may retrieve incomplete or less relevant information for ambiguous questions.
9. **Document Processing Time:** Large PDF documents may require additional processing time.

## 12. Future Improvements

The Campus Knowledge Assistant can be improved further by implementing the following features:

1. **Multiple Document Support:** Allow users to upload and search across multiple college documents simultaneously.
2. **More File Formats:** Add support for DOCX, TXT, and other document formats.
3. **User Authentication:** Introduce secure student and administrator login functionality.
4. **Chat History Storage:** Store previous conversations in a database.
5. **Advanced Retrieval:** Implement improved retrieval techniques such as hybrid search and reranking.
6. **Multilingual Support:** Allow students to ask questions in different languages.
7. **Admin Dashboard:** Provide an interface for administrators to manage college documents.
8. **Improved Source Citations:** Display detailed citations for all passages used in an answer.
9. **Cloud Deployment:** Deploy the application using Streamlit Community Cloud or another cloud platform.
10. **Voice Interaction:** Add speech-to-text and text-to-speech capabilities.
11. **OCR Integration:** Support scanned PDF documents using Optical Character Recognition.
12. **Performance Optimization:** Improve document processing and retrieval efficiency.

---

## Conclusion

The Campus Knowledge Assistant demonstrates how Retrieval-Augmented Generation can be used to build a practical AI-powered information retrieval system.

By combining Python, Streamlit, LangChain, Hugging Face Embeddings, ChromaDB, and the Groq API, the project provides an interactive platform for retrieving information from college PDF documents.

The system follows a structured RAG pipeline involving document extraction, text chunking, embedding generation, vector storage, semantic retrieval, and AI-powered response generation.

This project provides practical experience in Generative AI, Large Language Models, vector databases, prompt engineering, and Retrieval-Augmented Generation.

It also creates a foundation for developing more advanced AI-powered educational assistance systems in the future.

**Project Name:** Campus Knowledge Assistant  
**Project Type:** Generative AI / Retrieval-Augmented Generation (RAG)  
Name : Swarna Pathak 

The screenshot below shows the successfully running Campus Knowledge Assistant application.
(https://drive.google.com/file/d/1SVJaQwb0HiNjHdome7CmiVEzUiG1nyjo/view?usp=sharing)
