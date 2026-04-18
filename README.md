# 📚 LangChain AI Study Assistant

An AI-powered study assistant built with **LangChain** that uses **Retrieval-Augmented Generation (RAG)** and **agents** to answer questions from documents, maintain conversation history, and utilise external tools such as a calculator.

---

## 🚀 Features

- 📄 Load and process PDF documents
- 🔍 Retrieval-Augmented Generation (RAG) for document Q&A
- 🤖 LLM-powered conversational agent
- 🧠 Conversation memory (chat history)
- 🧮 Tool usage (e.g. calculator for math tasks)
- ⚡ Built using LangChain + OpenAI

---

## 🧠 How It Works

1. PDF documents are loaded and split into chunks  
2. Text chunks are converted into embeddings  
3. Embeddings are stored in a vector database (FAISS)  
4. User queries retrieve relevant chunks  
5. An LLM generates answers using retrieved context  
6. An agent decides when to use tools or chat normally  

---

## ⚙️ Installation

```bash
pip install langchain langchain-community langchain-openai langchain-text-splitters faiss-cpu pypdf python-dotenv
```
---

## 🔑 API Key Requirement (IMPORTANT)

This project requires your own OpenAI API key.

You must create a .env file in the root directory:

```bash
OPENAI_API_KEY=your_api_key_here
```

Or set it as an environment variable:

```bash
export OPENAI_API_KEY="your_api_key_here"
```

⚠️ Do NOT hardcode your API key in the source code.
⚠️ Do NOT commit your .env file to GitHub.

---

## Run the Project

```bash
python main.py
```

