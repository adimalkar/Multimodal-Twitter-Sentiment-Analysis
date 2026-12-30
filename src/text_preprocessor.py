from __future__ import annotations

import html
import re
from collections.abc import Iterable
from typing import Any

_URL_SENTINEL = "\x00url\x00"
_MENTION_SENTINEL = "\x00mention\x00"

_ZERO_WIDTH_RE = re.compile(r"[\x00\u200b\u200c\u200d\ufeff\u2060]")
_UNICODE_SPACE_RE = re.compile(r"[\xa0\u2000-\u200a\u202f\u205f\u3000]")
_QUOTE_TRANS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})

_ELONGATION_RE = re.compile(r"([a-zA-Z])\1{2,}", re.IGNORECASE)
_CAMEL_LOWER_UPPER_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_ACRONYM_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_ALPHA_DIGIT_RE = re.compile(r"([a-zA-Z])(\d)")
_DIGIT_ALPHA_RE = re.compile(r"(\d)([a-zA-Z])")

_SCOPE_TOKEN_RE = re.compile(
    r"""^(["'(\[{\u2018\u201c«]*)(.+?)([.!?,;:\u2026"')\]}\u2019\u201d»]*)$"""
)

# Curated ASCII emoticons mapped to sentiment-preserving words.
_EMOTICON_MAP: dict[str, str] = {
    ":-)": "smile",
    ":)": "smile",
    "(:": "smile",
    "(-:": "smile",
    "=)": "smile",
    ":]": "smile",
    ":-D": "laugh",
    ":D": "laugh",
    "=D": "laugh",
    "xD": "laugh",
    "XD": "laugh",
    "^_^": "happy",
    "^^": "happy",
    "<3": "love",
    "</3": "heartbreak",
    ":-(": "sad",
    ":(": "sad",
    "):": "sad",
    ")-:": "sad",
    "=(": "sad",
    ":[": "sad",
    ":'(": "cry",
    ":'-(": "cry",
    "T_T": "cry",
    "ToT": "cry",
    ";-)": "wink",
    ";)": "wink",
    ";D": "wink",
    ":-P": "playful",
    ":P": "playful",
    ":-p": "playful",
    ":p": "playful",
    ";P": "playful",
    ":-/": "skeptical",
    ":/": "skeptical",
    ":-\\": "skeptical",
    ":\\": "skeptical",
    "-_-": "annoyed",
    ":-O": "surprised",
    ":O": "surprised",
    ":-o": "surprised",
    ":o": "surprised",
}

# Curated high-frequency sentiment emojis mapped to descriptive words.
_EMOJI_MAP: dict[str, str] = {
    "😀": "happy",
    "😃": "happy",
    "😄": "happy",
    "😁": "happy",
    "😊": "happy",
    "🙂": "smile",
    "😇": "blessed",
    "😂": "laugh",
    "🤣": "laugh",
    "😍": "love",
    "🥰": "love",
    "😘": "love",
    "❤️": "love",
    "❤": "love",
    "💕": "love",
    "💖": "love",
    "💗": "love",
    "💙": "love",
    "💚": "love",
    "💜": "love",
    "💔": "heartbreak",
    "😢": "sad",
    "😭": "cry",
    "😞": "sad",
    "😔": "sad",
    "😟": "worried",
    "😕": "confused",
    "🙁": "sad",
    "☹️": "sad",
    "☹": "sad",
    "😡": "angry",
    "🤬": "angry",
    "😠": "angry",
    "😤": "frustrated",
    "😱": "shocked",
    "😨": "scared",
    "😰": "anxious",
    "🙄": "eyeroll",
    "😒": "annoyed",
    "🤢": "disgusted",
    "🤮": "disgusted",
    "👍": "thumbs up",
    "👎": "thumbs down",
    "👏": "applause",
    "🙌": "celebrate",
    "🎉": "celebrate",
    "🔥": "fire",
    "💯": "perfect",
    "🙏": "please",
    "✨": "sparkle",
    "⭐": "star",
    "😴": "tired",
    "😎": "cool",
    "🤔": "thinking",
}

_EMOJI_STOP_CHARS = (
    "".join(sorted({c for k in _EMOJI_MAP for c in k} | {"\ufe0f"}))
    + "\U0001f3fb-\U0001f3ff"
)

_EMOTICON_PATTERN = re.compile(
    rf"(?:^|(?<=[\s\"'(\[{{\u2018\u201c«{_EMOJI_STOP_CHARS}]))("
    + "|".join(re.escape(k) for k in sorted(_EMOTICON_MAP, key=len, reverse=True))
    + rf")(?=$|[\s.!?,;:\u2026\"')\]}}\u2019\u201d»{_EMOJI_STOP_CHARS}])"
)

_WRAPPED_PUNCT_EMOTICON_RE = re.compile(
    r"""^(["'(\[{\u2018\u201c«]*)(?P<emo>"""
    + "|".join(
        re.escape(k)
        for k in sorted(
            (k for k in _EMOTICON_MAP if not any(c.isalnum() for c in k)),
            key=len,
            reverse=True,
        )
    )
    + r""")([.!?,;:\u2026"')\]}\u2019\u201d»]*)$"""
)

_EMOJI_PATTERN = re.compile(
    "("
    + "|".join(re.escape(k) for k in sorted(_EMOJI_MAP, key=len, reverse=True))
    + r")[\ufe0f\U0001f3fb-\U0001f3ff]*"
)

# Unambiguous contractions (both standard apostrophe and common tweet typos).
_CONTRACTION_MAP: dict[str, str] = {
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "shan't": "shall not",
    "ain't": "is not",
    "aint": "is not",
    "don't": "do not",
    "dont": "do not",
    "doesn't": "does not",
    "doesnt": "does not",
    "didn't": "did not",
    "didnt": "did not",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "arent": "are not",
    "wasn't": "was not",
    "wasnt": "was not",
    "weren't": "were not",
    "werent": "were not",
    "haven't": "have not",
    "havent": "have not",
    "hasn't": "has not",
    "hasnt": "has not",
    "hadn't": "had not",
    "hadnt": "had not",
    "couldn't": "could not",
    "couldnt": "could not",
    "wouldn't": "would not",
    "wouldnt": "would not",
    "shouldn't": "should not",
    "shouldnt": "should not",
    "mustn't": "must not",
    "mustnt": "must not",
    "needn't": "need not",
    "i'm": "i am",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "you're": "you are",
    "you've": "you have",
    "you'll": "you will",
    "you'd": "you would",
    "he's": "he is",
    "he'll": "he will",
    "he'd": "he would",
    "she's": "she is",
    "she'll": "she will",
    "she'd": "she would",
    "it's": "it is",
    "it'll": "it will",
    "it'd": "it would",
    "we're": "we are",
    "we've": "we have",
    "we'll": "we will",
    "we'd": "we would",
    "they're": "they are",
    "they've": "they have",
    "they'll": "they will",
    "they'd": "they would",
    "that's": "that is",
    "there's": "there is",
    "here's": "here is",
    "what's": "what is",
    "who's": "who is",
    "where's": "where is",
    "when's": "when is",
    "why's": "why is",
    "how's": "how is",
    "let's": "let us",
    "y'all": "you all",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "got to",
}

_CONTRACTION_PATTERN = re.compile(
    r"\b("
    + "|".join(re.escape(k) for k in sorted(_CONTRACTION_MAP, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)

# Unambiguous Twitter slang and abbreviations.
_SLANG_MAP: dict[str, str] = {
    "idk": "i do not know",
    "imo": "in my opinion",
    "imho": "in my opinion",
    "tbh": "to be honest",
    "smh": "shaking my head",
    "omg": "oh my god",
    "ngl": "not going to lie",
    "nvm": "never mind",
    "btw": "by the way",
    "fyi": "for your information",
    "irl": "in real life",
    "thx": "thank you",
    "ty": "thank you",
    "pls": "please",
    "plz": "please",
    "gr8": "great",
    "b4": "before",
    "luv": "love",
    "ily": "i love you",
    "lol": "laugh",
    "lmao": "laugh",
    "rofl": "laugh",
    "brb": "be right back",
    "gtg": "got to go",
    "ttyl": "talk to you later",
    "afaik": "as far as i know",
    "w/o": "without",
    "u": "you",
    "ur": "your",
}

_SLANG_PATTERN = re.compile(
    r"(?<!\w\.)(?<![\w'-])\b("
    + "|".join(re.escape(k) for k in sorted(_SLANG_MAP, key=len, reverse=True))
    + r")\b(?!\.\w)(?![\w'-])",
    re.IGNORECASE,
)

_NEGATION_CONTRACTIONS = frozenset(
    k
    for k, v in _CONTRACTION_MAP.items()
    if "cannot" in v.split() or "not" in v.split()
)
_PUNCT_EMOTICONS_LOWER = frozenset(
    k.lower() for k in _EMOTICON_MAP if any(not c.isalnum() for c in k)
)

_NEGATION_CUES = frozenset(
    {
        "not",
        "no",
        "never",
        "neither",
        "nor",
        "none",
        "nobody",
        "nothing",
        "nowhere",
        "hardly",
        "barely",
        "scarcely",
        "cannot",
    }
)
_CLAUSE_BREAK_WORDS = frozenset(
    {"but", "however", "although", "though", "yet", "except"}
)
_CLAUSE_PUNCT = frozenset({".", "!", "?", ",", ";", ":", "\u2026"})


def _collapse_elongation(text: str) -> str:
    """Collapse runs of 3+ identical letters to 2, preserving bare `www.` prefixes."""

    def _sub(match: re.Match[str]) -> str:
        token = match.group(0)
        if len(token) == 3 and token.lower() == "www":
            start, end = match.start(), match.end()
            before_ok = start == 0 or not (
                text[start - 1].isalnum() or text[start - 1] == "_"
            )
            after_ok = end < len(text) and text[end] == "."
            if before_ok and after_ok:
                return token
        return token[0] * 2

    return _ELONGATION_RE.sub(_sub, text)


def _has_elongation(word: str) -> bool:
    """Return True if a token has an elongated letter run other than bare `www.`."""
    return _collapse_elongation(word) != word


def _normalize_unicode(text: str) -> str:
    """Unescape HTML entities and normalize zero-width, space, and quote chars."""
    cleaned = html.unescape(text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _UNICODE_SPACE_RE.sub(" ", cleaned)
    return cleaned.translate(_QUOTE_TRANS)


def _match_case(source: str, replacement: str) -> str:
    """Adjust replacement casing to match the source token when preserving case."""
    if len(source) > 1 and source.isupper():
        return replacement.upper()
    if source and source[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _replace_with_map(
    text: str,
    pattern: re.Pattern[str],
    mapping: dict[str, str],
    preserve_case: bool,
) -> str:
    """Substitute mapped tokens case-insensitively while optionally preserving case."""

    def _sub(match: re.Match[str]) -> str:
        token = match.group(0)
        replacement = mapping[token.lower()]
        return _match_case(token, replacement) if preserve_case else replacement

    return pattern.sub(_sub, text)


_NEGATION_PRONOUN_STEMS = frozenset({"nobody", "nothing", "nowhere"})


def _is_negation_cue(token: str) -> bool:
    """Return True if a normalized lowercase token introduces negation."""
    if (
        token in _NEGATION_CUES
        or token.endswith("n't")
        or token in _NEGATION_CONTRACTIONS
    ):
        return True
    if token.endswith(("'s", "'d", "'ll")):
        return token.rsplit("'", 1)[0] in _NEGATION_PRONOUN_STEMS
    return False


def _split_hashtag_text(tag: str) -> str:
    """Split CamelCase, acronym, underscore, and alphanumeric hashtag tokens."""
    parts = tag.replace("_", " ")
    parts = _CAMEL_ACRONYM_RE.sub(r"\1 \2", parts)
    parts = _CAMEL_LOWER_UPPER_RE.sub(r"\1 \2", parts)
    parts = _ALPHA_DIGIT_RE.sub(r"\1 \2", parts)
    parts = _DIGIT_ALPHA_RE.sub(r"\1 \2", parts)
    return " ".join(parts.split())


class TweetPreprocessor:
    """
    Advanced text preprocessing and normalization pipeline tailored for
    multimodal Twitter sentiment analysis models (e.g., BART, BERT, RoBERTa, Bi-LSTM, SVM).

    Handles Twitter-specific artifacts (retweets, handles, URLs, hashtags,
    emoticons, emojis, contractions, slang, elongations, and negations)
    while preserving sentiment-bearing signals.
    """

    def __init__(
        self,
        preserve_hashtags: bool = True,
        lowercase: bool = True,
        split_hashtags: bool = True,
        url_token: str = "",
        mention_token: str = "",
        strip_rt: bool = True,
        expand_contractions: bool = True,
        normalize_elongation: bool = True,
        normalize_emoticons: bool = True,
        normalize_emojis: bool = True,
        normalize_slang: bool = True,
        mark_negation: bool = False,
    ):
        self.preserve_hashtags = preserve_hashtags
        self.lowercase = lowercase
        self.split_hashtags = split_hashtags
        self.url_token = url_token
        self.mention_token = mention_token
        self.strip_rt = strip_rt
        self.expand_contractions = expand_contractions
        self.normalize_elongation = normalize_elongation
        self.normalize_emoticons = normalize_emoticons
        self.normalize_emojis = normalize_emojis
        self.normalize_slang = normalize_slang
        self.mark_negation = mark_negation

        # Regex patterns for Twitter-specific tokens
        self.url_pattern = re.compile(
            r"(?<!\w)(?:https?://|(?<![.@])www\.)"
            r"(?=[^\W_]|\[)"
            rf"(?:[^\s()<>[\]{{}}\"'«»\u2026{_EMOJI_STOP_CHARS}]"
            r"|\([^\s()]*\)|\[[^\s\[\]]*\])+?"
            rf"(?=[.!?,:;\"'()<>[\]{{}}«»\u2026]*"
            rf"(?:\s|$|[{_EMOJI_STOP_CHARS}]))",
            re.IGNORECASE,
        )
        self.mention_pattern = re.compile(r"(?<![\w.])@\w+")
        self.rt_prefix_pattern = re.compile(
            r"^\s*RT\b(?:\s*:|\s+(?=@\w+))",
            re.IGNORECASE,
        )
        self.leading_mention_colon_pattern = re.compile(r"^(\s*@\w+)\s*:\s*")
        self.hashtag_pattern = re.compile(r"#(\w+)")
        self.whitespace_pattern = re.compile(r"\s+")

    def _replace_hashtags(self, text: str) -> str:
        """Keep, split, or remove hashtags based on configuration."""
        if not self.preserve_hashtags:
            return self.hashtag_pattern.sub(" ", text)
        if not self.split_hashtags:
            return self.hashtag_pattern.sub(r" \1 ", text)
        return self.hashtag_pattern.sub(
            lambda m: f" {_split_hashtag_text(m.group(1))} ",
            text,
        )

    def scope_negations(self, text: str) -> str:
        """
        Append `_NEG` to tokens within the scope of a negation cue until
        clause-ending punctuation or a contrastive conjunction.
        """
        if not isinstance(text, str) or not text:
            return ""

        negating = False
        result: list[str] = []

        for token in text.split():
            if token in (_URL_SENTINEL, _MENTION_SENTINEL):
                result.append(token)
                continue

            if token in _EMOTICON_MAP or token.lower() in _PUNCT_EMOTICONS_LOWER:
                result.append(token)
                continue

            if not any(c.isalnum() for c in token):
                result.append(token)
                wrapped_emo = _WRAPPED_PUNCT_EMOTICON_RE.match(token)
                if wrapped_emo:
                    if any(ch in _CLAUSE_PUNCT for ch in wrapped_emo.group(3)):
                        negating = False
                elif any(ch in _CLAUSE_PUNCT for ch in token):
                    negating = False
                continue

            token_match = _SCOPE_TOKEN_RE.match(token)
            leading, core, trailing = (
                token_match.groups() if token_match else ("", token, "")
            )
            lower_core = core.replace("’", "'").lower()

            rest = token[len(leading) :]
            url_match = self.url_pattern.match(rest)
            is_url = url_match is not None and not any(
                c.isalnum() for c in rest[url_match.end() :]
            )
            is_mention = self.mention_pattern.fullmatch(core) is not None

            if (
                is_url
                or is_mention
                or core in _EMOTICON_MAP
                or lower_core in _PUNCT_EMOTICONS_LOWER
            ):
                result.append(token)
            elif lower_core in _CLAUSE_BREAK_WORDS:
                negating = False
                result.append(token)
            elif _is_negation_cue(lower_core):
                negating = True
                result.append(token)
            elif negating and any(c.isalnum() for c in core):
                result.append(f"{leading}{core}_NEG{trailing}")
            else:
                result.append(token)

            if any(ch in _CLAUSE_PUNCT for ch in trailing):
                negating = False

        return " ".join(result)

    def clean_text(self, text: str) -> str:
        """
        Cleans and normalizes a raw tweet string for NLP tokenization/embeddings.

        Args:
            text (str): Raw tweet content.

        Returns:
            str: Cleaned text suitable for tokenizer or vectorizer ingestion.
        """
        if not isinstance(text, str):
            return ""

        # 1. Normalize Unicode artifacts and unescape HTML entities
        cleaned = _normalize_unicode(text)

        # 2. Strip retweet prefix and optional colon after leading @mention
        if self.strip_rt:
            cleaned = self.rt_prefix_pattern.sub("", cleaned)
            cleaned = self.leading_mention_colon_pattern.sub(r"\1 ", cleaned)

        # 3. Remove or normalize URLs and @mentions before emoticon/slang rules
        url_rep = f" {_URL_SENTINEL} " if self.url_token else " "
        cleaned = self.url_pattern.sub(url_rep, cleaned)

        mention_rep = f" {_MENTION_SENTINEL} " if self.mention_token else " "
        cleaned = self.mention_pattern.sub(mention_rep, cleaned)

        # 4. Normalize ASCII emoticons and Unicode emojis
        if self.normalize_emoticons:
            cleaned = _EMOTICON_PATTERN.sub(
                lambda m: f" {_EMOTICON_MAP[m.group(1)]} ",
                cleaned,
            )
        if self.normalize_emojis:
            cleaned = _EMOJI_PATTERN.sub(
                lambda m: f" {_EMOJI_MAP[m.group(1)]} ",
                cleaned,
            )

        # 5. Handle hashtags (with optional CamelCase splitting before lowercasing)
        cleaned = self._replace_hashtags(cleaned)

        # 6. Normalize repeated letters (3+ -> 2, preserving valid doubles like 'good')
        if self.normalize_elongation:
            cleaned = _collapse_elongation(cleaned)

        # 7. Expand contractions and normalize Twitter slang
        preserve_case = not self.lowercase
        if self.expand_contractions:
            cleaned = _replace_with_map(
                cleaned,
                _CONTRACTION_PATTERN,
                _CONTRACTION_MAP,
                preserve_case=preserve_case,
            )
        if self.normalize_slang:
            cleaned = _replace_with_map(
                cleaned,
                _SLANG_PATTERN,
                _SLANG_MAP,
                preserve_case=preserve_case,
            )

        # 8. Optional lowercasing
        if self.lowercase:
            cleaned = cleaned.lower()

        # 9. Optional negation scoping (kept before restoring special placeholders)
        if self.mark_negation:
            cleaned = self.scope_negations(cleaned)

        # 10. Restore configured URL/mention tokens without altering their casing
        if self.url_token:
            cleaned = cleaned.replace(_URL_SENTINEL, self.url_token)
        if self.mention_token:
            cleaned = cleaned.replace(_MENTION_SENTINEL, self.mention_token)

        # 11. Collapse redundant whitespace and trim
        return self.whitespace_pattern.sub(" ", cleaned).strip()

    def batch_process(
        self,
        tweets: Iterable[Any] | None,
        drop_empty: bool = False,
    ) -> list[str]:
        """
        Process an iterable of tweet strings in sequence.

        Args:
            tweets: Iterable of raw tweet strings (handles None/non-string items safely).
            drop_empty: When True, omit entries whose cleaned result is empty.

        Returns:
            List of cleaned tweet strings.
        """
        if tweets is None:
            return []
        cleaned = [self.clean_text(tweet) for tweet in tweets]
        if drop_empty:
            return [item for item in cleaned if item]
        return cleaned

    def _count_negations(self, text: str) -> int:
        """Count negation cues in raw text (including apostrophe contractions)."""
        normalized = _normalize_unicode(text).lower()
        tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", normalized)
        return sum(1 for tok in tokens if _is_negation_cue(tok))

    def _empty_features(self) -> dict[str, Any]:
        return {
            "caps_ratio": 0.0,
            "exclamation_count": 0,
            "question_count": 0,
            "hashtags": [],
            "mention_count": 0,
            "url_count": 0,
            "emoji_count": 0,
            "elongated_count": 0,
            "has_negation": False,
            "cleaned_text": "",
        }

    def extract_features(self, text: str) -> dict[str, Any]:
        """
        Extract structural sentiment cues before cleaning alongside cleaned text.

        Returns:
            Dict containing structural counts/ratios, hashtags, and cleaned_text.
        """
        if not isinstance(text, str):
            return self._empty_features()

        normalized = _normalize_unicode(text)
        if not normalized.strip():
            return self._empty_features()

        words = normalized.split()
        content_words: list[str] = []
        for w in words:
            if w.rstrip(":").upper() == "RT":
                continue
            if self.url_pattern.search(w) or self.mention_pattern.search(w):
                stripped = self.mention_pattern.sub("", self.url_pattern.sub("", w))
                if not any(c.isalnum() for c in stripped):
                    continue
                w = stripped
            content_words.append(w)
        caps_count = sum(
            1
            for w in content_words
            if w.isupper() and sum(1 for c in w if c.isalpha()) > 1
        )
        caps_ratio = round(caps_count / max(len(content_words), 1), 4)

        url_matches = self.url_pattern.findall(normalized)
        text_without_urls = self.url_pattern.sub(" ", normalized)
        text_without_urls_or_mentions = self.mention_pattern.sub(" ", text_without_urls)

        hashtags = self.hashtag_pattern.findall(text_without_urls)
        mention_count = len(self.mention_pattern.findall(text_without_urls))
        url_count = len(url_matches)
        emoji_count = len(_EMOJI_PATTERN.findall(text_without_urls))
        elongated_count = sum(1 for w in content_words if _has_elongation(w))
        has_negation = self._count_negations(text_without_urls_or_mentions) > 0

        return {
            "caps_ratio": caps_ratio,
            "exclamation_count": text_without_urls.count("!"),
            "question_count": text_without_urls.count("?"),
            "hashtags": hashtags,
            "mention_count": mention_count,
            "url_count": url_count,
            "emoji_count": emoji_count,
            "elongated_count": elongated_count,
            "has_negation": has_negation,
            "cleaned_text": self.clean_text(text),
        }
