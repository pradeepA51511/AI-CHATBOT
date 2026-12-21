import hashlib
import html
import io
import json
import os
import tempfile
import time
import uuid
from pathlib import Path

import streamlit as st
from docx import Document as WordDocument
from dotenv import load_dotenv
from groq import APIError, Groq
from httpx import TimeoutException
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from streamlit.errors import StreamlitSecretNotFoundError

load_dotenv()

INDEX_DIR = Path(".faiss")
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip() or "openai/gpt-oss-120b"
MODEL_PREFERENCE = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TRANSCRIPTION_MODEL = "whisper-large-v3-turbo"
NON_CHAT_MODEL_MARKERS = (
    "whisper",
    "tts",
    "guard",
    "compound",
    "speech",
    "audio",
    "embedding",
    "moderation",
    "transcription",
    "playai",
    "orpheus",
    "voice",
    "allam-2-7b",
    "preview",
    "deprecated",
)
DEFAULT_SYSTEM_PROMPT = (
    "You are AskAI, a helpful assistant. Answer clearly, accurately, and naturally. "
    "Never reply with only “I don't know”; explain what is missing, correct false premises politely, "
    "and suggest a useful next question. India has a Prime Minister at the national level; Chief Ministers "
    "lead individual states. If asked who the Chief Minister of India is, explain that there is no national "
    "Chief Minister and identify Narendra Modi as Prime Minister (as of December 2026). If asked for a "
    "state's current Chief Minister, name the officeholder only when you can do so reliably."
)
DOCUMENT_RULES = (
    "Use only the supplied document context to answer document questions. If the context supports the answer, "
    "begin with [[FROM_DOCUMENT]] and give the answer. If the requested information is not there, begin with "
    "[[NOT_FOUND]], say naturally that you couldn't find it in the document, then offer one or two relevant "
    "facts the document does contain and suggest a useful follow-up. Never use outside knowledge as evidence. "
    "Do not answer with only “I don't know”.\n\nDocument context:\n"
)
EXAMPLE_PROMPTS = (
    "Explain how rainbows form in simple terms.",
    "Help me plan a relaxing weekend.",
    "Who is the chief minister of India?",
    "What are three ways to save energy at home?",
)
DOC_INTENT_TERMS = (
    "document",
    "file",
    "resume",
    "résumé",
    "cv",
    "attachment",
    "attached",
    "uploaded",
    "upload",
    "pdf",
    "docx",
    "txt file",
    "in my",
    "in this",
    "according to",
    "does it mention",
    "does my",
)
DOCUMENT_RELEVANCE_SCORE = 1.15


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource
def get_llm(api_key, model_name, temperature):
    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        streaming=True,
    )


def get_api_key():
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GROQ_API_KEY")
    except StreamlitSecretNotFoundError:
        return None


def fetch_text_models(api_key):
    model_ids = {
        model.id
        for model in Groq(api_key=api_key).models.list().data
        if model.id
        and not any(marker in model.id.lower() for marker in NON_CHAT_MODEL_MARKERS)
    }
    preferred = [model for model in MODEL_PREFERENCE if model in model_ids]
    return preferred + sorted(model_ids.difference(preferred))


@st.cache_data(ttl=300, show_spinner=False)
def get_text_models(api_key):
    return fetch_text_models(api_key)


def model_not_found(error):
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        details = body.get("error", body)
        if isinstance(details, dict) and details.get("code") == "model_not_found":
            return True
    return getattr(error, "code", None) == "model_not_found" or (
        getattr(error, "status_code", None) == 404
        and "model_not_found" in str(error).lower()
    )


def next_model(api_key, current_model):
    return next(
        (name for name in fetch_text_models(api_key) if name != current_model),
        None,
    )


def groq_error_message(error):
    status = getattr(error, "status_code", None)
    if status in (401, 403):
        return "Groq rejected the API key. Check GROQ_API_KEY in your .env or Streamlit secrets."
    if status == 404:
        return "Groq could not find this model. Choose another available chat model and try again."
    if status == 429:
        return "Groq is rate-limiting requests or the account has reached its limit. Try again later."
    if isinstance(error, TimeoutException) or "timeout" in type(error).__name__.lower():
        return "Groq took too long to respond. Please try again."
    if status and status >= 500:
        return "Groq is temporarily unavailable. Please try again shortly."
    return "Groq could not complete the request. Please try again."


def read_uploaded_file(uploaded_file):
    name = uploaded_file.name
    suffix = Path(name).suffix.lower()
    content = uploaded_file.getvalue()
    if not content:
        raise ValueError(f"{name} is empty.")

    if suffix == ".pdf":
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", dir=".", delete=False) as temp_file:
                temp_file.write(content)
                temp_path = temp_file.name
            documents = PyPDFLoader(temp_path).load()
        except Exception as error:
            raise ValueError(f"Could not read {name}. Check that it is a valid, readable PDF.") from error
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
        for document in documents:
            document.metadata["source"] = name
        if not any(document.page_content.strip() for document in documents):
            raise ValueError(f"{name} contains no readable text.")
        return documents

    if suffix == ".docx":
        try:
            word_doc = WordDocument(io.BytesIO(content))
            text = "\n".join(
                [paragraph.text.strip() for paragraph in word_doc.paragraphs if paragraph.text.strip()]
                + [
                    " | ".join(cell.text.strip() for cell in row.cells)
                    for table in word_doc.tables
                    for row in table.rows
                    if any(cell.text.strip() for cell in row.cells)
                ]
            )
        except Exception as error:
            raise ValueError(f"Could not read {name}. Check that it is a valid, readable DOCX file.") from error
    elif suffix == ".txt":
        try:
            text = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError as error:
            raise ValueError(f"Could not read {name}. Save the text file as UTF-8 and try again.") from error
    else:
        raise ValueError(f"{name} is not supported. Attach a PDF, DOCX, or TXT file.")

    if not text.strip():
        raise ValueError(f"{name} contains no readable text.")
    return [Document(page_content=text, metadata={"source": name, "page": None})]


def add_documents(files):
    current_store = st.session_state.vector_store
    known_hashes = st.session_state.file_hashes
    new_documents = []
    added_files = {}
    for uploaded_file in files:
        try:
            content = uploaded_file.getvalue()
            digest = hashlib.sha256(content).hexdigest()
            if digest in known_hashes:
                continue
            documents = read_uploaded_file(uploaded_file)
        except ValueError as error:
            st.error(str(error))
            return False
        except Exception:
            st.error(f"Could not read {uploaded_file.name}. Check that it is a supported, readable file.")
            return False
        for document in documents:
            document.metadata["askai_file_hash"] = digest
        new_documents.extend(documents)
        added_files[digest] = uploaded_file.name

    if not new_documents:
        if not added_files:
            st.info("These files are already attached to this chat.")
        return True

    try:
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
        ).split_documents(new_documents)
    except Exception:
        st.error("Could not split the attached files into searchable text.")
        return False
    if not chunks:
        st.error("No readable text chunks were found in the attached files.")
        return False

    file_ids = {}
    ids = [uuid.uuid4().hex for _ in chunks]
    for document_id, chunk in zip(ids, chunks):
        digest = chunk.metadata["askai_file_hash"]
        file_ids.setdefault(digest, []).append(document_id)

    try:
        embeddings = get_embeddings()
        if current_store is None:
            current_store = FAISS.from_documents(chunks, embeddings, ids=ids)
        else:
            current_store.add_documents(chunks, ids=ids)
        current_store.save_local(str(INDEX_DIR))
    except Exception:
        st.error("Could not index the attached files. Please try again.")
        return False

    st.session_state.vector_store = current_store
    known_hashes.update(added_files)
    st.session_state.file_chunk_ids.update(file_ids)
    st.session_state.active_files.update(added_files)
    return True


def remove_document(file_hash):
    chunk_ids = st.session_state.file_chunk_ids.get(file_hash, [])
    try:
        if st.session_state.vector_store is not None and chunk_ids:
            st.session_state.vector_store.delete(ids=chunk_ids)
            if st.session_state.vector_store.index.ntotal:
                st.session_state.vector_store.save_local(str(INDEX_DIR))
            else:
                st.session_state.vector_store = None
    except Exception:
        st.error("Could not remove this document from the chat. Please try again.")
        return False
    st.session_state.file_hashes.discard(file_hash)
    st.session_state.file_chunk_ids.pop(file_hash, None)
    st.session_state.active_files.pop(file_hash, None)
    return True


def retrieve_documents(vector_store, question):
    matches = vector_store.similarity_search_with_score(question, k=4)
    relevant = [
        (document, float(score))
        for document, score in matches
        if float(score) <= DOCUMENT_RELEVANCE_SCORE
    ]
    normalized = question.casefold()
    explicit_intent = any(term in normalized for term in DOC_INTENT_TERMS)
    if not explicit_intent and (
        ("chief minister" in normalized and "india" in normalized)
        or earlier_chat_question(question)
    ):
        return "general", []
    if explicit_intent:
        return "document", matches
    if relevant:
        return "document", relevant
    return "general", []


def earlier_chat_question(question):
    normalized = question.casefold()
    phrases = (
        "earlier messages",
        "previous messages",
        "earlier conversation",
        "previous conversation",
        "our last chat",
        "our previous chat",
        "previous chat",
        "earlier chat",
        "last time we talked",
        "what did we talk about",
        "what did we discuss",
        "what did i ask",
        "what did i tell you",
        "what did i mention",
        "what were we talking about",
        "what were we discussing earlier",
        "before this chat",
    )
    return any(phrase in normalized for phrase in phrases)


def missing_document_reply(context):
    facts = " ".join(line.strip() for line in context.splitlines() if line.strip())[:280]
    detail = f' The retrieved text includes: “{facts}…”' if facts else ""
    return (
        "I couldn't find that detail in your document."
        f"{detail} You could ask about one of these details or another section."
    )


def transcribe_audio(audio_file, api_key):
    audio = audio_file.getvalue()
    if not audio:
        raise ValueError(
            "The audio recording is empty. Please allow microphone access from the lock icon in your browser and record again."
        )
    try:
        result = Groq(api_key=api_key).audio.transcriptions.create(
            model=TRANSCRIPTION_MODEL,
            file=(audio_file.name or "recording.wav", audio, audio_file.type or "audio/wav"),
            response_format="text",
        )
        transcript = result if isinstance(result, str) else result.text
    except Exception as error:
        hint = " Allow microphone access from the lock icon in your browser if recording is unavailable."
        raise RuntimeError(groq_error_message(error) + hint) from error
    if not transcript.strip():
        raise ValueError("No speech was detected. Please record a clear voice message.")
    return transcript.strip()


def build_messages(system_prompt, history, question, context=None):
    messages = [SystemMessage(content=system_prompt)]
    if context is not None:
        messages.append(SystemMessage(content=DOCUMENT_RULES + context))
    messages.extend(
        HumanMessage(content=item["content"])
        if item["role"] == "user"
        else AIMessage(content=item["content"])
        for item in history[-10:]
        if item["role"] in ("user", "assistant")
    )
    messages.append(HumanMessage(content=question))
    return messages


def model_stream(prompt, api_key, model_name, temperature):
    for chunk in get_llm(api_key, model_name, temperature).stream(prompt):
        if isinstance(chunk.content, str) and chunk.content:
            yield chunk.content


def stream_with_fallback(prompt, api_key, model_name, temperature, used_model):
    emitted = False
    try:
        for text in model_stream(prompt, api_key, model_name, temperature):
            emitted = True
            yield text
        return
    except APIError as error:
        if emitted or not model_not_found(error):
            raise
        fallback = next_model(api_key, model_name)
        if not fallback:
            raise
        used_model[0] = fallback
        yield from model_stream(prompt, api_key, fallback, temperature)


def clean_document_stream(stream, document_used):
    markers = (("[[FROM_DOCUMENT]]", True), ("[[NOT_FOUND]]", False))
    buffered = ""
    classified = False
    for token in stream:
        if classified:
            yield token
            continue
        buffered += token
        candidate = buffered.lstrip()
        matched = next(
            ((marker, used) for marker, used in markers if candidate.startswith(marker)),
            None,
        )
        if matched:
            marker, document_used[0] = matched
            classified = True
            answer_part = candidate[len(marker):]
            if answer_part:
                yield answer_part
            continue
        if any(marker.startswith(candidate) for marker, _ in markers):
            continue
        document_used[0] = True
        classified = True
        yield buffered
        buffered = ""
    if not classified and buffered:
        yield buffered


def useful_answer_stream(stream):
    buffered = ""
    canonical = "i don't know"
    for token in stream:
        buffered += token
        normalized = buffered.strip().strip(" .!?").casefold()
        if not normalized or canonical.startswith(normalized):
            continue
        yield buffered
        yield from stream
        return
    if buffered:
        normalized = buffered.strip().strip(" .!?").casefold()
        if normalized == canonical:
            yield "I can't verify that from what you've shared. Add a little more context, and I'll help you work it out."
        else:
            yield buffered


def render_sources(sources):
    if sources:
        with st.expander("Sources"):
            for source in sources:
                page = source.metadata.get("page")
                page_name = f"page {page + 1}" if isinstance(page, int) else "page n/a"
                st.markdown(f"**{source.metadata.get('source', 'Unknown file')}** — {page_name}")
                st.caption(source.page_content[:300])


def copy_button(text):
    button_id = "copy-" + uuid.uuid4().hex
    value = json.dumps(text, ensure_ascii=True).replace("</", "<\\/")
    markup = (
        f'<button id="{button_id}" class="askai-copy" style="color:#b7bbca;background:transparent;'
        'border:0;padding:7px 10px;cursor:pointer;font:inherit;font-size:13px;border-radius:10px;">Copy</button>'
        f"<script>(()=>{{const b=document.getElementById('{button_id}');"
        "b.addEventListener('click',async()=>{try{"
        f"await navigator.clipboard.writeText({value});"
        "b.textContent='Copied';setTimeout(()=>b.textContent='Copy',1200);"
        "}catch{b.textContent='Copy unavailable';}});})();</script>"
    )
    st.html(markup, unsafe_allow_javascript=True)


def regenerate_last_answer():
    messages = st.session_state.messages
    if messages and messages[-1]["role"] == "assistant":
        messages.pop()
    user_message = next(
        (message for message in reversed(messages) if message["role"] == "user"),
        None,
    )
    if user_message:
        st.session_state.regenerate_question = user_message["content"]


def render_message(message, show_actions=False):
    with st.chat_message(message["role"]):
        if message["role"] == "user" and message.get("files"):
            chips = " ".join(f"`📎 {name.replace('`', '')}`" for name in message["files"])
            st.markdown(chips)
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if message.get("model"):
                st.caption(
                    f"{message['model']} · {message.get('duration', 0):.2f} s · "
                    f"{'From document' if message.get('answer_source') == 'document' else 'General knowledge'}"
                )
            render_sources(message.get("sources", []))
            if show_actions:
                copy_col, regenerate_col, _ = st.columns((2, 3, 7))
                with copy_col:
                    copy_button(message["content"])
                with regenerate_col:
                    if st.button("Regenerate", key=f"regenerate-{uuid.uuid4().hex}"):
                        regenerate_last_answer()
                        st.rerun()


def chat_markdown(messages):
    lines = ["# AskAI chat", ""]
    for message in messages:
        speaker = "You" if message["role"] == "user" else "AskAI"
        lines.extend((f"## {speaker}", ""))
        if message.get("files"):
            lines.extend((f"Attachments: {', '.join(message['files'])}", ""))
        lines.extend((message["content"], ""))
        if message["role"] == "assistant" and message.get("model"):
            lines.extend(
                (
                    f"*Model: {message['model']} · Response time: {message.get('duration', 0):.2f} s*",
                    "",
                )
            )
            for source in message.get("sources", []):
                page = source.metadata.get("page")
                page_name = f"page {page + 1}" if isinstance(page, int) else "page n/a"
                lines.extend((f"*Source: {source.metadata.get('source', 'Unknown file')}, {page_name}*", ""))
    return "\n".join(lines)


def reset_chat():
    st.session_state.messages = []
    st.session_state.vector_store = None
    st.session_state.file_hashes = set()
    st.session_state.file_chunk_ids = {}
    st.session_state.active_files = {}
    st.session_state.pop("regenerate_question", None)


st.set_page_config(page_title="AskAI", page_icon="💬")
st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
    [data-testid="stMain"] .block-container { max-width: 800px; padding: 2rem 1.25rem 8rem; }
    [data-testid="stChatMessage"] { border: 0; padding: .65rem .15rem; gap: .75rem; }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
      width: fit-content; max-width: 88%; margin-left: auto; padding: .85rem 1.1rem;
      border-radius: 1.35rem; background: #222638;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
      background: transparent; padding-left: 0; padding-right: 0;
    }
    [data-testid="stChatInput"] {
      border-radius: 1.8rem; background: #171923; border: 1px solid #343747;
      box-shadow: 0 8px 30px rgba(0,0,0,.24); padding: .45rem .7rem;
    }
    [data-testid="stChatInput"]:focus-within { border-color: #9384f5; }
    [data-testid="stAppViewContainer"] button {
      border-radius: 1rem; transition: background .16s ease, border-color .16s ease;
    }
    .askai-greeting { margin: 22vh 0 2rem; text-align: center; font-size: 2.15rem; }
    [data-testid="stSidebar"] { border-right: 1px solid #252834; }
    [data-testid="stAppDeployButton"], footer, #MainMenu { visibility: hidden; }
    .askai-copy {
      color: #b7bbca; background: transparent; border: 0; padding: .4rem .65rem;
      cursor: pointer; font: inherit; font-size: .82rem;
    }
    .askai-copy:hover { color: #f0efff; background: #202231; border-radius: .7rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("AskAI")

for key, initial in (
    ("messages", []),
    ("vector_store", None),
    ("file_hashes", set()),
    ("file_chunk_ids", {}),
    ("active_files", {}),
):
    if key not in st.session_state:
        st.session_state[key] = initial

api_key = get_api_key()
with st.sidebar:
    if st.button("＋  New chat", use_container_width=True):
        reset_chat()
        st.rerun()
    st.download_button(
        "Download chat (.md)",
        data=chat_markdown(st.session_state.messages),
        file_name="askai-chat.md",
        mime="text/markdown",
        disabled=not st.session_state.messages,
        use_container_width=True,
    )
    with st.expander("Settings", expanded=False):
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.05)
        system_prompt = st.text_area(
            "System prompt",
            value=DEFAULT_SYSTEM_PROMPT,
            height=110,
        )
    with st.expander("About", expanded=False):
        st.caption("Built with Streamlit, LangChain, Groq, FAISS, and MiniLM embeddings.")

if api_key:
    try:
        models = get_text_models(api_key)
    except Exception as error:
        st.error(groq_error_message(error))
        models = []
else:
    models = []

model_options = [GROQ_MODEL] + [name for name in models if name != GROQ_MODEL]
model_options = list(dict.fromkeys(model_options))
if any(marker in model_options[0].lower() for marker in NON_CHAT_MODEL_MARKERS):
    model_options = [name for name in models if name not in model_options]
    model_options = [name for name in MODEL_PREFERENCE if name in models] + model_options
    if not model_options:
        model_options = ["openai/gpt-oss-120b"]
if not api_key:
    st.error("Add GROQ_API_KEY to your .env file or Streamlit secrets to start chatting.")

for message_index, saved_message in enumerate(st.session_state.messages):
    is_last_answer = (
        saved_message["role"] == "assistant"
        and not any(
            item["role"] == "user"
            for item in st.session_state.messages[message_index + 1:]
        )
    )
    render_message(saved_message, show_actions=is_last_answer)

if not st.session_state.messages:
    st.markdown("<h1 class='askai-greeting'>What can I help you with?</h1>", unsafe_allow_html=True)
    prompt_rows = (st.columns(2), st.columns(2))
    example_question = None
    for row_index, row in enumerate(prompt_rows):
        for column_index, column in enumerate(row):
            prompt_index = row_index * 2 + column_index
            prompt = EXAMPLE_PROMPTS[prompt_index]
            if column.button(prompt, key=f"suggestion-{prompt_index}", use_container_width=True):
                example_question = prompt
else:
    example_question = None

model_column, active_files_column = st.columns((3, 5))
with model_column:
    selected_model = st.selectbox(
        "Model",
        model_options,
        index=model_options.index(st.session_state.get("selected_model", GROQ_MODEL))
        if st.session_state.get("selected_model", GROQ_MODEL) in model_options
        else 0,
        key="selected_model",
        label_visibility="collapsed",
        help="Choose a Groq chat model",
    )
with active_files_column:
    if st.session_state.active_files:
        file_columns = st.columns(min(len(st.session_state.active_files), 4))
        for file_index, (file_hash, name) in enumerate(st.session_state.active_files.items()):
            column = file_columns[file_index % len(file_columns)]
            chip_col, remove_col = column.columns((5, 1))
            chip_col.markdown(f"`📎 {html.escape(name)}`")
            if remove_col.button("×", key=f"remove-{file_hash}", help=f"Remove {name}"):
                if remove_document(file_hash):
                    st.rerun()

chat_input = st.chat_input(
    "Message AskAI...",
    accept_file="multiple",
    file_type=["pdf", "docx", "txt"],
    accept_audio=True,
)

question = example_question
regenerate_question = st.session_state.pop("regenerate_question", None)
is_regenerate = regenerate_question is not None
if regenerate_question is not None:
    question = regenerate_question
attached_files = []
audio_recording = None
if chat_input is not None:
    if isinstance(chat_input, str):
        question = chat_input.strip() or None
    else:
        question = chat_input.text.strip() or None
        attached_files = chat_input.files
        audio_recording = chat_input.audio

no_history_reply = (
    bool(question)
    and not st.session_state.messages
    and not is_regenerate
    and earlier_chat_question(question)
)
if chat_input is not None and not question and not attached_files and audio_recording is None:
    st.error(
        "Enter a message, attach a file, or record audio. If your microphone is blocked, allow access from the lock icon in your browser."
    )
elif question or attached_files or audio_recording is not None:
    if not api_key and not no_history_reply:
        st.error("A Groq API key is required. Add GROQ_API_KEY to your .env file or Streamlit secrets.")
    else:
        if attached_files and not add_documents(attached_files):
            st.stop()
        if audio_recording is not None:
            try:
                question = transcribe_audio(audio_recording, api_key)
            except Exception as error:
                st.error(str(error) if isinstance(error, (RuntimeError, ValueError)) else groq_error_message(error))
                st.stop()
        elif not question and attached_files:
            question = "Summarize the attached documents."

        if question:
            file_names = [file.name for file in attached_files]
            if not is_regenerate:
                st.session_state.messages.append(
                    {"role": "user", "content": question, "files": file_names}
                )
                render_message(st.session_state.messages[-1])

            sources = []
            context = None
            answer_source = "general"
            if st.session_state.vector_store is not None:
                try:
                    route, matches = retrieve_documents(
                        st.session_state.vector_store,
                        question,
                    )
                    if route == "document":
                        answer_source = "document"
                        sources = [document for document, _ in matches]
                        context = "\n\n".join(document.page_content for document in sources)
                except Exception:
                    st.error("Could not search the attached documents. Try starting a new chat and reattaching them.")
                    st.stop()

            messages = build_messages(
                system_prompt.strip() or DEFAULT_SYSTEM_PROMPT,
                st.session_state.messages[:-1],
                question,
                context,
            )
            used_model = [selected_model]
            document_used = [False]
            started = time.perf_counter()
            try:
                with st.chat_message("assistant"):
                    if no_history_reply:
                        response = "This is a new chat, so I have no earlier messages."
                        st.markdown(response)
                    else:
                        response_stream = stream_with_fallback(
                            messages,
                            api_key,
                            selected_model,
                            temperature,
                            used_model,
                        )
                        if answer_source == "document":
                            response_stream = clean_document_stream(
                                response_stream,
                                document_used,
                            )
                        response_stream = useful_answer_stream(response_stream)
                        with st.spinner("Thinking..."):
                            response = st.write_stream(response_stream)
                    duration = time.perf_counter() - started
                    if not response:
                        response = missing_document_reply(context or "") if answer_source == "document" else (
                            "I couldn't form a useful reply just now. Please try rephrasing your question."
                        )
                        st.markdown(response)
                    if answer_source == "document" and not document_used[0]:
                        sources = []
                    if response:
                        st.caption(
                            f"{used_model[0]} · {duration:.2f} s · "
                            f"{'From document' if answer_source == 'document' else 'General knowledge'}"
                        )
                        render_sources(sources)
                        assistant_message = {
                            "role": "assistant",
                            "content": response,
                            "model": used_model[0],
                            "duration": duration,
                            "sources": sources,
                            "answer_source": answer_source,
                        }
                        st.session_state.messages.append(assistant_message)
                        copy_col, regenerate_col, _ = st.columns((2, 3, 7))
                        with copy_col:
                            copy_button(response)
                        with regenerate_col:
                            if st.button("Regenerate", key=f"regenerate-current-{uuid.uuid4().hex}"):
                                regenerate_last_answer()
                                st.rerun()
            except Exception as error:
                st.error(groq_error_message(error))
