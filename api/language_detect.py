import re

_ARABIC_RE = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_LATIN_RE = re.compile(r"[A-Za-z]")

# Below this fraction of Arabic-script letters (out of all EN+AR letters),
# a mixed-language query is called English; above it, Arabic. See
# language-detection.md for how this threshold was chosen and its accuracy.
ARABIC_RATIO_THRESHOLD = 0.3

# Arabizi (Arabic written in Latin letters/digits, e.g. "kif ba3mal top up")
# has zero Arabic-Unicode characters, so the script-ratio check above can
# never see it - a genuinely different signal is needed. Two heuristics:
# (1) a digit standing in for an Arabic letter in the middle of a word
# (2,3,5,6,7,8,9 for ء/ع/خ/ط/ح/ق/ص - extremely common in Arabizi, extremely
# rare in real English words), and (2) a short list of very common
# Levantine-Arabizi function words. See dialect-tests.md for measured
# accuracy and what still gets missed.
_ARABIZI_EMBEDDED_DIGIT_RE = re.compile(r"[A-Za-z]+[23567890][A-Za-z]+")
_ARABIZI_WORDS = {
    "kif", "kifak", "kifik", "shu", "sho", "shou", "eshi", "ishi",
    "wein", "wen", "leish", "laish", "mesh", "msh", "hala", "halla2",
    "ba3d", "ba3ad", "enta", "enti", "inta", "inti", "howa", "heya",
    "hon", "hnak", "ma3", "3ala", "3an", "ay", "azay", "izzayak",
    "tamam", "yalla", "habibi", "sah", "aywa", "walla", "khalas",
    "3andi", "3andak", "bado", "badi", "3amel", "3am", "shway",
    # Common Arabizi greetings/closings - added so a bare "marhaba"/"ahlan"/
    # "salam"/"shukran" (no digits, no other Arabizi word nearby) still
    # routes to Arabic instead of defaulting to English for lack of any
    # other signal.
    "marhaba", "marhabtain", "ahlan", "ahlain", "yahala", "salam",
    "shukran", "yislamo", "tislam", "mashkoor",
}


def looks_like_arabizi(text: str) -> bool:
    if _ARABIZI_EMBEDDED_DIGIT_RE.search(text):
        return True
    words = re.findall(r"[A-Za-z]+", text.lower())
    return any(w in _ARABIZI_WORDS for w in words)


# Small talk with no real question attached - answered directly with no
# retrieval (see looks_like_greeting()/looks_like_closing() below), instead
# of running FAQ retrieval (which was never going to match "hi" or "thank
# you") and landing on the refusal path. That matters even when the
# generated reply text happens to sound fine ("You're welcome!") - the
# frontend still shows the "Not covered / out of scope" banner alongside it,
# since refused is still true underneath. This fixes the actual routing,
# not just the wording.
_GREETING_PHRASES = {
    # English
    "hi", "hello", "hey", "hiya", "howdy", "greetings",
    "good morning", "good afternoon", "good evening",
    # Arabic script (normalized: alef forms unified, taa marbuta -> haa,
    # no diacritics/tatweel - matches normalize_arabic()'s output)
    "مرحبا", "مرحبتين", "اهلا", "اهلين", "هلا", "هلا فيك", "يا هلا",
    "السلام عليكم", "وعليكم السلام", "سلام", "صباح الخير", "مساء الخير",
    "صباح النور", "مساء النور",
    # Arabizi (Latin-script transliterations of the same words)
    "marhaba", "marhabtain", "ahlan", "ahlain", "hala", "halla2", "yahala",
    "salam", "salamu alaikum", "salamualaikum", "sabah el kheir",
    "sabah al kheir", "masa el kheir", "masa al kheir", "sabah ennour",
    "masa ennour",
}

_CLOSING_PHRASES = {
    # English
    "thank you", "thanks", "thank you so much", "thanks a lot",
    "ok thank you", "okay thank you", "ok thanks", "okay thanks",
    "thanks a bunch", "much appreciated", "no thanks", "bye", "goodbye",
    "bye bye", "see you", "that's all", "that is all", "no that's all",
    "nothing else",
    # Arabic script
    "شكرا", "شكرا لك", "شكرا جزيلا", "يعطيك العافيه", "تسلم", "تسلملي",
    "مشكور", "الله يعطيك العافيه", "مع السلامه", "الله يسلمك",
    "خلص شكرا", "ماشي شكرا", "تمام شكرا",
    # Arabizi
    "shukran", "shukran ktir", "shukran jazilan", "yislamo", "tislam",
    "mashkoor", "ma3 el salame", "maa el salama", "khalas shukran",
    "tamam shukran", "thanks ktir",
}

_SMALL_TALK_MAX_WORDS = 6  # a real question rarely fits in this few words total
_SMALL_TALK_TRIM_RE = re.compile(r'^[\s!؟?.,؛;\-"\']+|[\s!؟?.,؛;\-"\']+$')


def _looks_like_small_talk(text: str, phrases: set[str]) -> bool:
    """Shared matcher behind looks_like_greeting()/looks_like_closing():
    true only when the whole message reduces to one of the given phrases
    with almost nothing left over - "hi", "مرحبا كيفك", "ok thank you".
    Deliberately narrow: "hi, how do I check my balance?" must NOT match,
    since dropping a real question would be worse than the problem this is
    meant to fix. Works for English, Arabic-script, and Arabizi phrasing in
    one pass, since normalize_arabic() is a no-op on Latin text and
    .lower() is a no-op on Arabic text - no need to know the detected
    language ahead of time."""
    from Ingestion.ingest import normalize_arabic

    normalized = _SMALL_TALK_TRIM_RE.sub("", text).lower()
    normalized = normalize_arabic(normalized)
    if not normalized:
        return False
    if len(normalized.split()) > _SMALL_TALK_MAX_WORDS:
        return False

    for phrase in phrases:
        phrase_normalized = normalize_arabic(phrase.lower())
        if phrase_normalized in normalized:
            remainder = normalized.replace(phrase_normalized, "", 1)
            remainder_words = [w for w in re.findall(r"\w+", remainder) if len(w) > 2]
            if len(remainder_words) <= 2:
                return True
    return False


def looks_like_greeting(text: str) -> bool:
    return _looks_like_small_talk(text, _GREETING_PHRASES)


def looks_like_closing(text: str) -> bool:
    return _looks_like_small_talk(text, _CLOSING_PHRASES)


def detect_language(text: str) -> str:
    arabic_chars = len(_ARABIC_RE.findall(text))
    latin_chars = len(_LATIN_RE.findall(text))
    total = arabic_chars + latin_chars
    if total == 0:
        return "en"  # no alphabetic signal at all (digits/punctuation only) - default to English
    if arabic_chars / total > ARABIC_RATIO_THRESHOLD:
        return "ar"
    if looks_like_arabizi(text):
        return "ar"
    return "en"
