# Enterprise AI Research Assistant (EARA)

An AI-powered research assistant for intelligent document analysis, semantic search, and Retrieval-Augmented Generation (RAG).

EARA is a full-stack application that helps users upload documents, extract information, search content, ask questions, and generate document-based answers with relevant citations.

## Features

- PDF document upload and processing.
- Text extraction and intelligent chunking.
- Machine learning-based document classification.
- Semantic, keyword, and hybrid search.
- RAG-based question answering.
- Document summarisation and comparison.
- Source-based answers with page citations.
- User authentication and chat history.
- Local and cloud-based LLM integration.

## Tech Stack

- **Frontend:** React, TypeScript, Vite
- **Backend:** Python, FastAPI
- **Database:** SQLite
- **Machine Learning:** TensorFlow, Keras, Scikit-learn
- **Document Processing:** PyMuPDF
- **Retrieval:** TF-IDF, LSA, BM25
- **LLM Integration:** Ollama, OpenAI Responses API
- **Testing:** Pytest, Postman
- **Tools:** Git, GitHub, Docker

## LLM Integration

The application uses a modular LLM architecture implemented in `src/rag/llm.py`.

Supported providers:

- **Local LLM:** Local answer-generation fallback.
- **Ollama:** Integration with locally hosted language models.
- **OpenAI:** Integration through the OpenAI Responses API.

The provider can be configured through environment variables, allowing different LLM providers without changing the core retrieval workflow.

## Project Workflow

1. Upload and validate PDF documents.
2. Extract and clean document text.
3. Divide content into manageable chunks.
4. Classify documents using machine learning.
5. Index content for semantic and keyword retrieval.
6. Retrieve relevant information for user queries.
7. Generate grounded answers with document citations.

## Team Contributions

| Team Member | Contribution |
|---|---|
| **Jyoti Rana** | Frontend development and UI implementation |
| **Meenakshi Jeena** | Frontend development and UI implementation |
| **Gayathri Padalia** | Backend development and API implementation |

**Collaborative Work:** All team members worked together on frontend-backend integration, application testing, debugging, machine learning model training and evaluation, and overall project development.

## Run Locally

### Backend

```bash
git clone https://github.com/gayatripadalia/Enterprise-AI-Research-Assistant.git
cd Enterprise-AI-Research-Assistant

python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn main:app --reload
```

### Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

## Testing

```bash
pytest
```

Frontend build:

```bash
cd frontend
npm run build
```

## Future Scope

- Advanced document retrieval and ranking.
- Support for additional document formats.
- Enhanced LLM capabilities.
- Improved analytics and evaluation.
- Scalable enterprise document management.

---

**Developed collaboratively by Gayathri Padalia, Jyoti Rana, and Meenakshi Jeena.**

Department of Computer Applications  
Graphic Era Hill University, Haldwani Campus.
