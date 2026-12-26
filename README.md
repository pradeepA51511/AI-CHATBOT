# AskAI

AskAI is a Streamlit chat app for general questions, document Q&A, and voice messages.

**Live demo:** [askai-chatbot.streamlit.app](https://askai-chatbot.streamlit.app/)

## Screenshots

![AskAI general chat greeting](docs/screenshots/chat-hi.png)

![AskAI document upload and answer](docs/screenshots/document-upload.png)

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

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit interface, retrieval, file parsing and Groq integration |
| `chat_utils.py` | Stream marker handling, history detection and Markdown export |
| `tests/` | Offline regression tests for chat helpers |
| `docs/DEPLOY.md` | Deployment instructions |
| `docs/screenshots/` | Screenshots of the existing interface |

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

Follow [docs/DEPLOY.md](docs/DEPLOY.md) for the deployment steps and Secrets configuration. Document indexes stay in the current Streamlit session; the app does not write a shared FAISS index to disk. A process restart clears session data.

## Limitations

- A Groq account, an available chat model, and network access are required.
- Chat history and attached files belong to the current Streamlit session.
- Uploaded documents are not stored in a durable cloud database.
- Voice input requires browser microphone permission and Groq transcription access.
- Retrieval quality depends on the text extracted from each file and the question asked.
- The app has no authenticated accounts, rate limiting or durable per-user storage. Session state is not a substitute for an authenticated multi-tenant system.
- Extracted document passages and chat messages are sent to Groq for answers; audio recordings are sent for transcription. Use non-sensitive sample files for the public demo.
- Document grounding uses retrieval and model-generated markers; it is not an independently validated factuality check.

## Future improvements

- Add authentication and persistent, user-isolated document storage.
- Add retrieval evaluation and controls for inspecting or tuning relevance.
- Add support for more document formats and larger collections.
- Add automated integration tests for deployment and live model responses.


## Tests

```bash
python -m unittest discover -s tests -v
```

These offline tests cover split streaming markers, missing-document responses, history detection and chat export. They do not call a model, download embeddings, evaluate retrieval accuracy or certify the deployed app.

## Engineering follow-up

Before broader public use, add upload limits, request quotas, authenticated document ownership and a fixed evaluation set covering answerable and unanswerable questions. Keep those improvements measurable with recorded expected sources and failure cases.
