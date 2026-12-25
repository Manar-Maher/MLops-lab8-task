import html
import math
import os
import re
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool

SLIDES_PATH = Path(
    os.getenv(
        "SLIDES_PATH",
        Path(__file__).resolve().parent.parent / "data" / "AIS477_MLOps_Journey.pptx",
    )
)
STOPWORDS = set(
    "a an and are as at be by can do does for from how in is it its me my of on or "
    "that the their them this to used using was we what when where which why with you".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    #--> cut the plural s so "lakes" still matches "lake"
    return [
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        for w in words
        if w not in STOPWORDS
    ]


@lru_cache(maxsize=1)
def load_slides() -> dict[int, str]:
    """Read the text of every slide. A pptx is just a zip of xml files."""
    if not SLIDES_PATH.exists():
        raise FileNotFoundError(f"Put the lecture slides at {SLIDES_PATH}")
    slides = {}
    with zipfile.ZipFile(SLIDES_PATH) as deck:
        for name in deck.namelist():
            match = re.fullmatch(r"ppt/slides/slide(\d+)\.xml", name)
            if not match:
                continue
            xml = deck.read(name).decode("utf-8")
            lines = []
            for para in re.findall(r"<a:p[ >].*?</a:p>", xml, re.DOTALL):
                text = html.unescape("".join(re.findall(r"<a:t>(.*?)</a:t>", para, re.DOTALL)))
                #--> skip labels that repeat on every slide, they only add noise to the search
                if text.strip() and not re.match(
                    r"(Slide \d+ (\(source\)|–)|Illustrative teaching diagram|[\d /|]+$)", text.strip()
                ):
                    lines.append(text.strip())
            slides[int(match.group(1))] = "\n".join(lines)
    return dict(sorted(slides.items()))


def rank_slides(query: str, top_k: int = 5) -> list[int]:
    """BM25 ranking. No embedding model needed bc the deck is small."""
    docs = {n: Counter(tokenize(t)) for n, t in load_slides().items()}
    avg_len = sum(sum(d.values()) for d in docs.values()) / len(docs)
    scores = {}
    for n, doc in docs.items():
        score = 0.0
        for word in set(tokenize(query)):
            tf = doc[word]
            if tf:
                df = sum(1 for d in docs.values() if word in d)
                idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * sum(doc.values()) / avg_len))
        if score:
            scores[n] = score
    return sorted(scores, key=scores.get, reverse=True)[:top_k]


@tool
def search_slides(query: str) -> dict:
    """Search the AIS477 MLOps lecture slides. Input: a few keywords about ONE topic."""
    #--> string keys bc the checkpointer saves the state and json keys are strings
    return {str(n): load_slides()[n] for n in rank_slides(query)}
