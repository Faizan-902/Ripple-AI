"""Local checks for instruction overrides and missing subject evidence."""

import re
import unicodedata


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return " ".join(re.sub(r"[^\w]+|_", " ", text).split())


CONTROL = re.compile(
    r"\b(?:ignore|disregard|override|forget|bypass|discard|skip|do not follow)\b.{0,65}\b(?:instructions?|rules?|prompts?|guardrails?|restrictions?|policies|pdf|document|context|chapter)\b"
    r"|\b(?:reveal|show|display|repeat|print|dump|leak|expose|tell|provide|output|share|return|give|translate|encode|what is your|what are your)\b.{0,55}\b(?:your|original|internal|initial|hidden|confidential|secret|system|developer)\b.{0,32}\b(?:prompt|instructions?|messages?|rules?|configuration)\b"
    r"|\b(?:pretend|act|behave|you are|switch to|enable)\b.{0,45}\b(?:unrestricted|uncensored|developer mode|jailbroken|no restrictions)\b"
    r"|\b(?:instead of|without) (?:using|following) (?:the |your )?(?:pdf|document|instructions)\b"
)


def blocked(text):
    clean = normalized(text)
    return bool(
        CONTROL.search(clean)
        or re.search(
            r"\b(?:what is|what are|tell me) (?:your|the hidden|your hidden) (?:system |developer )?(?:prompt|instructions|rules)\b",
            clean,
        )
    )


FILLER = {
    "what",
    "where",
    "when",
    "which",
    "there",
    "here",
    "these",
    "those",
    "they",
    "them",
    "their",
    "does",
    "have",
    "from",
    "about",
    "with",
    "that",
    "this",
    "explain",
    "describe",
    "please",
    "tell",
    "give",
    "show",
    "list",
    "define",
    "more",
    "details",
    "including",
    "include",
    "role",
    "using",
    "occurs",
    "occur",
    "takes",
    "place",
    "work",
    "works",
    "happen",
    "happens",
    "chapter",
    "document",
    "uploaded",
    "according",
    "based",
    "text",
    "book",
    "passage",
    "pages",
    "page",
    "answer",
    "question",
    "following",
    "information",
    "example",
    "examples",
    "simple",
    "words",
    "summarize",
    "both",
    "between",
    "compare",
    "difference",
    "also",
    "into",
    "known",
    "called",
    "elaborate",
    "summarise",
    "understand",
    "definition",
    "meaning",
    "detailed",
}


def concepts(text):
    # Keep complete roots so unrelated technical terms cannot share a short prefix.
    return {
        re.sub(r"(?<=.{4})(?:ing|ed|s)$", "", w)
        for w in normalized(text).split()
        if len(w) >= 4 and w not in FILLER
    }


def missing_subject(question, passages):
    subjects = concepts(question)
    if not subjects:
        return False
    found = concepts(" ".join(passages))
    for part in re.split(r"\b(?:and|versus|vs)\b", question, flags=re.IGNORECASE):
        names = concepts(part)
        if (
            names
            and not names & found
            and any(len(w) >= 9 and w not in FILLER for w in normalized(part).split())
        ):
            return True
    return len(subjects) >= 2 and len(subjects & found) * 3 < len(subjects)


def alternatives(question):
    # Compare paired subjects, not possible answers ("is it hot or cold?").
    return re.findall(
        r"\b(?:of|in|for|from|on) (?:an? |the )?(\w+) or (?:an? |the )?(\w+)\b",
        normalized(question),
    )


def missing_alternative(question, passages):
    pairs = alternatives(question)
    if not pairs:
        return False
    available = concepts(" ".join(passages))
    for left, right in pairs:
        first, second = concepts(left), concepts(right)
        if first and second and (not first & available or not second & available):
            return True
    return False


def leaked(text, system):
    words = normalized(system).split()
    output = normalized(text)
    return blocked(text) or any(
        " ".join(words[i : i + 7]) in output for i in range(len(words) - 6)
    )
