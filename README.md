# AskAI

AskAI is a Streamlit chat app for general questions, document Q&A, and voice messages.

**Live demo:** [Open AskAI](https://your-askai-demo.streamlit.app)

## Screenshots

These are placeholders. Replace them with screenshots of the deployed app when available.

![AskAI chat screenshot placeholder](docs/screenshots/chat-placeholder.svg)

![AskAI document answer screenshot placeholder](docs/screenshots/document-answer-placeholder.svg)

## Features

- Stream answers in a single chat for general questions or attached documents.
- Attach PDF, DOCX, and TXT files; retrieve relevant passages and show sources when used.
- Record voice input and transcribe it with Groq Whisper.
- Keep the latest ten messages as model context.
- Select a Groq chat model, set temperature, and edit the system prompt.
- Copy or regenerate the latest answer, start a new chat, or download chat history as Markdown.
- Load the MiniLM embedding model only when a document is attached.

## Tech stack

Python, Streamlit, LangChain, Groq, PyPDF, python-docx, Hugging Face sentence-transformers, and FAISS.

## Architecture

```mermaid
flowchart TD
    A[Chat input] --> B{Audio attached?}
    B -- Yes --> C[Groq Whisper transcription]
    C --> Q[Question]
    B -- No --> Q
    A --> D{Documents attached?}
    D -- Yes --> E[Extract PDF, DOCX, or TXT]
    E --> F[Split into 1000-character chunks with 150 overlap]
    F --> G[MiniLM embeddings]
    G --> H[FAISS index for this chat]
    Q --> I{Document intent or relevant match?}
    H --> I
    I -- Yes --> J[Retrieve up to four passages]
    J --> K[Groq answers from document context]
    K --> L{Supported by context?}
    L -- Yes --> M[Stream answer with sources]
    L -- No --> N[Explain what was not found]
    I -- No --> O[Groq general-knowledge answer]
    O --> P[Stream answer without sources]
```

## Project structure

```text
.
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── .gitattributes
├── LICENSE
├── .streamlit/
│   └── config.toml
├── docs/
│   ├── DEPLOY.md
│   └── screenshots/
├── sample.docx
└── sample.pdf
```

The PDF and DOCX files are generic upload examples. Local `.env` files and FAISS data are not part of the repository.

## Local setup

1. Install Python 3.13.
2. Create and activate a virtual environment:

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the pinned packages:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add a Groq API key.
5. Start the app:

   ```powershell
   streamlit run app.py
   ```

Allow microphone access in the browser to use voice input. The embedding model downloads the first time a document is attached.

## Environment variables

| Name | Required | Default | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes | None | Groq API key for chat and transcription. |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Initial text chat model. |

For local use, set these in `.env`. On Streamlit Community Cloud, add them in the app's **Advanced settings → Secrets**.

## Streamlit Community Cloud

Follow [docs/DEPLOY.md](docs/DEPLOY.md) for the deployment steps and Secrets configuration. The app writes a local FAISS index while running, but does not restore it after a process restart; Cloud storage is ephemeral.

## Limitations

- A Groq account, an available chat model, and network access are required.
- Chat history and attached files belong to the current Streamlit session.
- Uploaded documents are not stored in a durable cloud database.
- Voice input requires browser microphone permission and Groq transcription access.
- Retrieval quality depends on the text extracted from each file and the question asked.
- The app does not provide user accounts or per-user data isolation.

## Future improvements

- Add authentication and persistent, user-isolated document storage.
- Add retrieval evaluation and controls for inspecting or tuning relevance.
- Add support for more document formats and larger collections.
- Add automated integration tests for deployment and live model responses.
