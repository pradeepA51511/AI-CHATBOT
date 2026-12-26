"""Pure chat formatting helpers; no UI, credentials or network calls."""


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
