# 🤖 Assistly – Intelligent Multi-Agent RAG System

### An AI-Powered Knowledge Assistant Using Agentic Retrieval-Augmented Generation

Assistly is an intelligent AI-powered document question-answering system that allows users to upload documents, build a searchable knowledge base, and ask questions using natural language.

It uses a **5-stage Agentic RAG Pipeline** consisting of Planner, Retriever, Critic, Synthesizer, and Verifier to improve information retrieval, answer generation, and response reliability.

The goal of Assistly is to make document understanding smarter, faster, and more reliable through multi-agent AI orchestration.

---

## 🌟 Key Features

- 📄 **Multi-Format Document Upload:** Upload PDF, TXT, Markdown, and JSON files.
- 🧠 **Knowledge Base Management:** Store and index documents for intelligent retrieval.
- 🔍 **Hybrid Search:** Combine semantic and keyword-based retrieval to find relevant information.
- 🤖 **Multi-Agent Architecture:** Process questions through five specialized AI agents.
- 💡 **Context-Aware Answers:** Generate answers using information from uploaded documents.
- 🔎 **Agent Trace:** Inspect the stages of the AI pipeline and agent decisions.
- 📚 **Source Citations:** Track the sources used to generate responses.
- 📝 **Quick Knowledge Indexing:** Add custom notes and knowledge snippets.
- ⚙️ **Configurable Top-K Retrieval:** Control how many relevant chunks are retrieved.
- 🔐 **User Authentication:** Access the application through a user account.

---

## 🏗️ System Architecture

Assistly follows a multi-stage Agentic RAG architecture.

```text
                 USER QUERY
                     |
                     v
              +--------------+
              |    PLANNER   |
              | Query Analysis|
              +--------------+
                     |
                     v
              +--------------+
              |   RETRIEVER  |
              | Hybrid Search|
              +--------------+
                     |
                     v
              +--------------+
              |    CRITIC    |
              | Result Review|
              +--------------+
                     |
                     v
              +--------------+
              |  SYNTHESIZER |
              | Answer Generation
              +--------------+
                     |
                     v
              +--------------+
              |   VERIFIER   |
              | Answer Checking
              +--------------+
                     |
                     v
              +--------------+
              | FINAL ANSWER |
              +--------------+
                     |
              +------+------+
              |             |
              v             v
          CITATIONS      AGENT TRACE
```

---

## 🧩 The Five AI Agents

| Agent | Responsibility |
|---|---|
| 1. Planner | Understands the user's query and creates a processing plan. |
| 2. Retriever | Searches the indexed knowledge base for relevant information. |
| 3. Critic | Evaluates retrieved information and identifies potential issues. |
| 4. Synthesizer | Generates a context-aware answer using retrieved information. |
| 5. Verifier | Checks the generated response against available evidence. |

Each stage contributes to the overall question-answering process.

---

## 🔄 How Assistly Works

**Step 1: Upload Documents**

Upload your knowledge files in supported formats:
- PDF
- TXT
- Markdown
- JSON

**Step 2: Document Processing**

The application processes documents and converts their content into searchable chunks.

**Step 3: Knowledge Indexing**

Documents and custom knowledge snippets are indexed for retrieval.

**Step 4: Ask Questions**

Enter a natural-language question related to your uploaded knowledge base.

**Step 5: Multi-Agent Processing**

The five agents process the question through the Agentic RAG pipeline.

**Step 6: Get Results**

Receive an AI-generated response with source citations and agent execution information.

---

## 🖥️ Application Interface

Assistly provides a dashboard with three primary sections:

### 1. Knowledge Base
- Upload documents.
- Add custom knowledge snippets.
- Index and manage documents.
- View indexed document information.

### 2. Agent Pipeline
- View the five-stage processing architecture.
- Ask questions about indexed documents.
- Configure Top-K retrieval.
- Execute the AI pipeline.

### 3. Agent Trace & Citations
- Inspect agent execution information.
- Review retrieval results.
- Explore source citations.
- Understand how responses are generated.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Google Gemini API | AI-powered language generation |
| HTML | Application structure |
| CSS | User interface styling |
| JavaScript | Frontend interactions |
| RAG | Context-aware question answering |
| Vector Search | Semantic information retrieval |
| Hybrid Search | Combining different retrieval methods |

*Note: Confirm the exact frameworks, embedding model, and vector database against your implementation before publishing.*

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Techie384/Assistly.git
```

```bash
cd Assistly
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory.

```env
GEMINI_API_KEY=your_gemini_api_key
```

Get your API key from Google AI Studio:

https://aistudio.google.com/

**Important:** Never upload your actual API key or `.env` file to GitHub.

### 5. Run the Application

Use the startup command corresponding to your backend framework.

For example, if your application uses Uvicorn:

```bash
uvicorn main:app --reload
```

Open your browser:

```text
http://127.0.0.1:8000/home
```

*Adjust the startup command according to your actual project entry point.*

---

## 📁 Project Structure

A suggested project organization:

```text
Assistly/
│
├── backend/
│   ├── agents/
│   │   ├── planner.py
│   │   ├── retriever.py
│   │   ├── critic.py
│   │   ├── synthesizer.py
│   │   └── verifier.py
│   │
│   ├── services/
│   ├── database/
│   └── main.py
│
├── frontend/
│   ├── templates/
│   ├── static/
│   │   ├── css/
│   │   ├── js/
│   │   └── images/
│
├── uploads/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*This is an illustrative structure. Your actual repository may differ.*

---

## 🎯 Project Objectives

- Build an intelligent document-based AI assistant.
- Implement a multi-agent question-answering workflow.
- Improve document retrieval using hybrid search.
- Generate context-aware responses.
- Improve response reliability through criticism and verification.
- Provide transparency through agent traces and citations.

---

## 🚀 Future Enhancements

Planned improvements for Assistly:

- [ ] Conversation history and memory.
- [ ] Advanced semantic search.
- [ ] Improved hallucination detection.
- [ ] Automatic query reformulation.
- [ ] Real-time agent execution visualization.
- [ ] Document preview and management.
- [ ] Export AI-generated answers as PDF.
- [ ] Support for additional document formats.
- [ ] Docker-based deployment.
- [ ] Cloud hosting and scalability.

---

## 🔒 Security

- Keep API credentials in environment variables.
- Never commit `.env` files.
- Validate uploaded files.
- Implement appropriate authentication and authorization.
- Protect sensitive user documents.
- Avoid exposing internal API credentials in frontend code.

---

## 👨‍💻 Developer

**Malay Adak**

B.Tech Student | Aspiring AI/ML Engineer

Brainware University

**Areas of Interest:**
- Artificial Intelligence
- Machine Learning
- Generative AI
- Large Language Models
- Agentic AI
- Retrieval-Augmented Generation

### Connect With Me

- **GitHub:** https://github.com/Techie384
- **LinkedIn:** https://www.linkedin.com/in/malay-adak-1b7209303

---

## ⭐ Support

If you find Assistly interesting, consider giving this repository a ⭐ on GitHub.

Your support and feedback are appreciated!

---

### 📜 License

This project is developed for educational and learning purposes. Add an appropriate open-source license before permitting reuse or redistribution.

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
