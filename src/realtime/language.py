"""
Language layer: recognised glosses <-> English (novelties N4 and N5).

* GlossToEnglish: ISL glosses -> readable English sentence.
    - Offline rule-based builder (default, no network): removes repeats, maps pronoun and
      greeting glosses, moves question words, inserts a copula for "<noun> <adjective>"
      patterns common in ISL (e.g. FAMILY BIG -> "The family is big.").
    - Optional Claude rewrite: if the `anthropic` package and credentials are available AND
      the user enables it, the gloss list is sent to Claude for a fluent sentence. Only the
      gloss words are sent - never video or landmarks. Falls back to the rule builder on any
      error, refusal or missing credentials.

* TextToSign: English text -> sequence of vocabulary signs with exemplar landmark sequences
  (one typical INCLUDE training clip per class), so a hearing person can reply and the
  skeleton animation shows the signs ("two-way" mode). Words outside the 262-sign vocabulary
  are returned as unknown so the UI can show them as text.
"""
from __future__ import annotations

import os
import re

# ----------------------------------------------------------------------------- vocabulary
PHRASES_FIRST = ["good morning", "good afternoon", "good evening", "good night", "how are you", "thank you",
                 "cell phone", "train station", "train ticket", "you (plural)", "big large", "small little",
                 "store or shop", "street or road", "race (ethnicity)", "ex. monsoon"]

SYNONYMS = {
    "big": "big large", "large": "big large", "small": "small little", "little": "small little",
    "shop": "store or shop", "store": "store or shop", "street": "street or road", "road": "street or road",
    "phone": "cell phone", "mobile": "cell phone", "monsoon": "ex. monsoon", "thanks": "thank you",
    "me": "i", "my": "i", "mine": "i", "him": "he", "his": "he", "her": "she", "hers": "she", "us": "we",
    "our": "we", "them": "they", "their": "they", "your": "you", "yours": "you", "hi": "hello",
    "tv": "television", "photo": "photograph", "colour": "colour", "color": "colour", "kid": "child",
    "children": "child", "kids": "child", "mom": "mother", "mum": "mother", "dad": "father", "pants": "pant",
    "clothes": "clothing", "shoe": "shoes", "glad": "pleased", "unwell": "sick", "ill": "sick",
}

PRONOUN_TEXT = {"i": "I", "you": "you", "you (plural)": "you all", "he": "he", "she": "she", "it": "it",
                "we": "we", "they": "they"}
GREETINGS = {"hello", "good morning", "good afternoon", "good evening", "good night", "thank you", "how are you"}
QUESTION_WORDS = {"what", "where", "when", "who", "why", "how", "which"}


def clean_label(label: str) -> str:
    """'48. Hello' -> 'hello'."""
    return re.sub(r"^\d+\.\s*", "", label).strip().lower()


def pretty(word: str) -> str:
    return {"big large": "big", "small little": "small", "store or shop": "shop", "street or road": "road",
            "ex. monsoon": "monsoon", "race (ethnicity)": "race", "you (plural)": "you all"}.get(word, word)


# ----------------------------------------------------------------------------- gloss -> English
class GlossToEnglish:
    def __init__(self, adjectives: set[str] | None = None):
        self.adjectives = adjectives or set()

    def rule_based(self, glosses: list[str]) -> str:
        words = []
        for g in glosses:
            w = clean_label(g)
            if not words or words[-1] != w:
                words.append(w)
        if not words:
            return ""
        out_parts, rest = [], []
        for w in words:
            if w in GREETINGS:
                out_parts.append({"how are you": "How are you?", "thank you": "Thank you."}.get(w, w.capitalize() + "."))
            else:
                rest.append(w)
        if rest:
            q = [w for w in rest if w in QUESTION_WORDS]
            body = [w for w in rest if w not in QUESTION_WORDS]
            toks = [PRONOUN_TEXT.get(w, pretty(w)) for w in body]
            # ISL often places the adjective after the noun with no copula: FAMILY BIG
            if len(body) == 2 and body[1] in self.adjectives and body[0] not in self.adjectives:
                subj = toks[0] if body[0] in PRONOUN_TEXT else f"the {toks[0]}"
                cop = "am" if body[0] == "i" else ("are" if body[0] in {"you", "we", "they", "you (plural)"} else "is")
                sent = f"{subj} {cop} {toks[1]}"
            else:
                sent = " ".join(toks)
            if q:
                sent = f"{q[0]} {sent}".strip()
                sent = sent[0].upper() + sent[1:] + "?"
            else:
                sent = sent[0].upper() + sent[1:] + "."
            out_parts.append(sent)
        return " ".join(out_parts)

    def llm(self, glosses: list[str]) -> str | None:
        """Optional Claude rewrite. Returns None if unavailable or on any failure."""
        if os.environ.get("ISL_ENABLE_LLM", "0") != "1" or not glosses:
            return None
        try:
            import anthropic
        except ImportError:
            return None
        words = [pretty(clean_label(g)) for g in glosses]
        try:
            client = anthropic.Anthropic()
            response = client.beta.messages.create(
                model="claude-opus-5-5",
                max_tokens=256,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": "low"},
                system=("You turn Indian Sign Language gloss sequences into one short, natural English sentence. "
                        "ISL glosses omit articles and copulas and often use topic-comment or SOV order. "
                        "Keep the meaning; do not add facts. Reply with the sentence only."),
                messages=[{"role": "user", "content": "Glosses: " + " | ".join(words)}],
            )
        except Exception:  # missing credentials, network, API error -> offline fallback
            return None
        if response.stop_reason == "refusal":
            return None
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        return text or None

    def __call__(self, glosses: list[str], use_llm: bool = False) -> dict:
        rule = self.rule_based(glosses)
        if use_llm:
            fluent = self.llm(glosses)
            if fluent:
                return {"sentence": fluent, "method": "claude", "rule_based": rule}
        return {"sentence": rule, "method": "rules", "rule_based": rule}


# ----------------------------------------------------------------------------- text -> sign
class TextToSign:
    def __init__(self, classes: list[str]):
        self.classes = classes
        self.lookup = {clean_label(c): i for i, c in enumerate(classes)}
        for c in classes:  # every alternative inside "a or b" / "a b" multi-name labels
            w = clean_label(c)
            for alt in re.split(r"\s+or\s+", w):
                self.lookup.setdefault(alt, self.lookup[w])

    def _resolve(self, word: str) -> int | None:
        for cand in (word, SYNONYMS.get(word), word.rstrip("s"), word[:-2] if word.endswith("es") else None):
            if cand and cand in self.lookup:
                return self.lookup[cand]
        return None

    def __call__(self, text: str) -> list[dict]:
        t = " " + re.sub(r"[^a-z\s()'.-]", " ", text.lower()) + " "
        t = re.sub(r"\s+", " ", t)
        tokens: list[str] = []
        i = 0
        words = t.strip().split(" ")
        while i < len(words):
            matched = False
            for ph in PHRASES_FIRST:
                n = len(ph.split(" "))
                if " ".join(words[i:i + n]) == ph and ph in self.lookup:
                    tokens.append(ph); i += n; matched = True
                    break
            if not matched:
                if words[i]:
                    tokens.append(words[i])
                i += 1
        out = []
        for tok in tokens:
            if tok in {"a", "an", "the", "is", "am", "are", "was", "were", "to", "of", "and"}:
                continue  # ISL has no sign for these function words
            idx = self._resolve(tok)
            out.append({"word": tok, "class_index": idx,
                        "label": None if idx is None else self.classes[idx], "known": idx is not None})
        return out
