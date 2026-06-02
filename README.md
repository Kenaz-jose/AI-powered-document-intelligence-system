# 📄 DocChat


---

## 🚀 Overview

**DocChat** is a Multi-Agent Retrieval-Augmented Generation (RAG) system designed to provide accurate, document-grounded answers from complex documents such as research papers, technical reports, legal contracts, and environmental studies.

While modern LLMs such as ChatGPT and DeepSeek are powerful, they often struggle with long documents, structured data, and factual consistency. They may overlook important information, misinterpret tables, or generate unsupported claims.

DocChat addresses these limitations through a verification-driven architecture that retrieves, analyzes, validates, and self-corrects responses before presenting them to the user.

---

## ✨ Features

* 📄 Upload and analyze large documents
* 🔍 Hybrid Retrieval (BM25 + Vector Search)
* 🤖 Multi-Agent Architecture
* ✅ Hallucination Detection & Verification
* 🔄 Self-Correcting Response Pipeline
* 📚 Multi-Document Support
* 💬 Natural Language Question Answering
* ⚠️ Irrelevant Query Detection
* 🖥️ Interactive Gradio Interface

---

## 🏗️ Architecture

<p align="center">
  <img src="images/architecture.jpg" width="1000">
</p>

---
### Components

#### 🔍 Hybrid Retriever

Combines BM25 keyword search and vector similarity search to retrieve the most relevant document chunks.

#### 🧠 Research Agent

Analyzes retrieved information and generates an initial response.

#### ✅ Verification Agent

Cross-checks the generated answer against the source documents and identifies unsupported claims.

#### 🔄 Self-Correction Mechanism

If inconsistencies are detected, the system automatically performs another retrieval and reasoning cycle to generate a corrected answer.

---

## 📸 Demo


<p align="center">
  <img src="images/demo1.png" width="850">
</p>


<p align="center">
  <img src="images/demo2.png" width="850">
</p>

---

## 📂 Project Structure

```text
DocChat/
│
├── agents/
├── config/
├── document_processor/
├── retriever/
├── utils/
│
├── app.py
├── requirements.txt
├── README.md
│
├── chroma_db/          # Local vector database (ignored)
├── document_cache/     # Cached processed documents (ignored)
└── images/
```

---

## 🛠️ Tech Stack

### Core Technologies

* Python
* LangChain
* LangGraph
* ChromaDB
* BM25 Retrieval
* Hugging Face Embeddings
* Groq LLMs
* Gradio

### AI Components

* Hybrid Retrieval
* Multi-Agent Workflow
* Hallucination Verification
* Self-Correcting Reasoning

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/Kenaz-jose/AI-powered-document-intelligence-system.git

cd DocChat
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key_here
```

### Run the Application

```bash
python app.py
```

The Gradio interface will launch locally in your browser.

---

## 🎯 Example Use Cases

* Research Paper Analysis
* Technical Report Exploration
* Environmental Report Question Answering
* Legal Document Analysis
* Multi-Document Information Retrieval
* Table and Structured Data Extraction
* Knowledge Discovery from Large Document Collections

---

## 🔮 Future Improvements

* OCR Support for Scanned PDFs
* Table-Aware Retrieval
* Automatic Citation Generation
* Multi-Modal Document Understanding
* Agent Memory and Conversation History
* Document Comparison Mode

---

## 🤝 Contributing

Contributions are welcome!

If you'd like to improve DocChat:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Open a pull request

---

## 📜 License

This project is licensed under the MIT License.

---

## ⭐ Acknowledgements

Special thanks to the open-source communities behind:

* LangChain
* LangGraph
* ChromaDB
* Hugging Face
* Gradio
* Groq

for providing the tools and frameworks that made this project possible.

---

<p align="center">
  If you found this project useful, consider giving it a ⭐ on GitHub.
</p>
