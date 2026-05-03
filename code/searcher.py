import os
import re
import math
from collections import Counter

MAX_CHUNKS   = 5
CHUNK_SIZE   = 600
OVERLAP      = 80

COMPANY_FOLDERS = {
    "HackerRank": os.path.join("..", "data", "hackerrank"),
    "Claude":      os.path.join("..", "data", "claude"),
    "Visa":        os.path.join("..", "data", "visa"),
    "Unknown":     os.path.join("..", "data"),
}

STOP_WORDS = {
    "the", "is", "and", "are", "was", "were", "have", "has", "had",
    "will", "would", "how", "when", "what", "where", "why", "this",
    "that", "with", "from", "into", "over", "under", "about", "for",
    "not", "but", "can", "also", "just", "your", "you", "my", "me",
    "our", "their", "its", "any", "all", "been", "being", "do",
    "does", "did", "get", "got", "set", "use", "used", "via", "per",
    "a", "an", "in", "on", "at", "to", "of", "or", "as", "by", "if",
    "so", "up", "no", "it", "we", "he", "she", "they", "be", "more",
    "than", "then", "there", "here", "some", "one", "two", "new",
    "now", "may", "please", "i", "which", "who"
}

def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOP_WORDS and len(w) > 2]

def _bigrams(tokens: list[str]) -> list[str]:
    return [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]

def _get_files(folder: str) -> list[str]:
    results = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.endswith((".md", ".txt")):
                results.append(os.path.join(root, f))
    return results

def _read(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    except Exception:
        return ""

def _chunk(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
    chunks = []
    current = ""
    for p in paras:
        if len(current) + len(p) < size:
            current = current + "\n\n" + p if current else p
        else:
            if current:
                chunks.append(current)
            current = p
    if current:
        chunks.append(current)

    final = []
    for c in chunks:
        if len(c) <= size:
            final.append(c)
        else:
            for i in range(0, len(c), size - overlap):
                final.append(c[i: i + size])
    return final

def _tfidf_score(query_tokens: list[str], chunk: str,
                 idf: dict[str, float]) -> float:
    chunk_tokens = _tokenize(chunk)
    chunk_freq   = Counter(chunk_tokens)
    total        = max(len(chunk_tokens), 1)

    score = 0.0
    for qt in query_tokens:
        tf = chunk_freq.get(qt, 0) / total
        score += tf * idf.get(qt, 1.0)

    q_bigrams = set(_bigrams(query_tokens))
    c_bigrams = set(_bigrams(chunk_tokens))
    score += len(q_bigrams & c_bigrams) * 0.5

    return score

def _build_idf(chunks: list[str]) -> dict[str, float]:
    N = max(len(chunks), 1)
    df: dict[str, int] = Counter()
    for c in chunks:
        for t in set(_tokenize(c)):
            df[t] += 1
    return {t: math.log(N / (df[t] + 1)) + 1.0 for t in df}

def search_corpus(ticket: dict, company: str) -> str:
    company = str(company).strip()
    folder  = COMPANY_FOLDERS.get(company, COMPANY_FOLDERS["Unknown"])

    if not os.path.isdir(folder):
        return "[Corpus folder not found]"

    files = _get_files(folder)
    if not files:
        return "[No documents in corpus folder]"

    raw_query = (
        str(ticket.get("issue",   "")) + " " +
        str(ticket.get("subject", ""))
    )
    query_tokens = _tokenize(raw_query)
    if not query_tokens:
        return "[Empty query — cannot retrieve]"

    all_chunks: list[tuple[str, str]] = []
    for path in files:
        content = _read(path)
        if not content:
            continue
        label = os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path)
        for chunk in _chunk(content):
            all_chunks.append((label, chunk))

    if not all_chunks:
        return "[No content found in corpus]"

    idf = _build_idf([c for _, c in all_chunks])

    scored: list[tuple[float, str, str]] = []
    for label, chunk in all_chunks:
        s = _tfidf_score(query_tokens, chunk, idf)
        scored.append((s, label, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [x for x in scored[:MAX_CHUNKS] if x[0] > 0.0]

    if not top:
        return "[No relevant documentation found for this query]"

    parts = []
    for score, label, chunk in top:
        parts.append(f"--- Source: {label} (relevance={score:.2f}) ---\n{chunk.strip()}")

    return "\n\n".join(parts)