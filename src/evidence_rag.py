import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def split_passages(text, mode="sentence", window_size=240, stride=120):
    passages = []
    if not text:
        return passages

    def add_passage(start, end):
        snippet = text[start:end]
        if not snippet.strip():
            return
        lead = len(snippet) - len(snippet.lstrip())
        tail = len(snippet) - len(snippet.rstrip())
        seg_start = start + lead
        seg_end = end - tail
        if seg_end <= seg_start:
            return
        passages.append(
            {
                "pid": len(passages),
                "start": seg_start,
                "end": seg_end,
                "text": text[seg_start:seg_end],
            }
        )

    if mode == "sentence":
        cursor = 0
        for match in re.finditer(r"[\.!\?;\n]", text):
            end = match.end()
            add_passage(cursor, end)
            cursor = end
        if cursor < len(text):
            add_passage(cursor, len(text))
    else:
        if not isinstance(window_size, int) or window_size <= 0:
            window_size = 240
        if not isinstance(stride, int) or stride <= 0:
            stride = window_size
        cursor = 0
        text_len = len(text)
        while cursor < text_len:
            end = min(text_len, cursor + window_size)
            add_passage(cursor, end)
            if end >= text_len:
                break
            cursor += stride

    return passages


class EvidenceRetriever:
    # Evidence RAG: retrieve the most relevant passages within the same document.
    def __init__(self, mode="sentence", window_size=240, stride=120, max_passages=256):
        self.mode = mode
        self.window_size = window_size
        self.stride = stride
        self.max_passages = max_passages
        self.passages = []
        self.vectorizer = None
        self.X = None

    def build(self, text):
        passages = split_passages(
            text,
            mode=self.mode,
            window_size=self.window_size,
            stride=self.stride,
        )
        if self.max_passages and len(passages) > self.max_passages:
            passages = passages[: self.max_passages]
        self.passages = passages
        texts = [p["text"] for p in passages]
        if texts:
            self.vectorizer = TfidfVectorizer()
            self.X = self.vectorizer.fit_transform(texts)
        else:
            self.vectorizer = None
            self.X = None

    def query(self, q, top_n=3):
        if not q or self.vectorizer is None or self.X is None:
            return []
        if not isinstance(top_n, int) or top_n <= 0:
            return []
        q_vec = self.vectorizer.transform([q])
        scores = cosine_similarity(q_vec, self.X).ravel()
        if scores.size == 0:
            return []
        order = np.argsort(scores)[::-1][:top_n]
        results = []
        for idx in order:
            passage = dict(self.passages[int(idx)])
            passage["score"] = float(scores[int(idx)])
            results.append(passage)
        return results

    def best_evidence_for_pair(
        self, head_text, tail_text, head_span=None, tail_span=None, top_n=3
    ):
        if isinstance(head_span, tuple) and isinstance(tail_span, tuple):
            hs, he = head_span
            ts, te = tail_span
            if (
                isinstance(hs, int)
                and isinstance(he, int)
                and isinstance(ts, int)
                and isinstance(te, int)
                and hs < he
                and ts < te
            ):
                for passage in self.passages or []:
                    start = passage.get("start")
                    end = passage.get("end")
                    if not isinstance(start, int) or not isinstance(end, int):
                        continue
                    if start <= hs < end and start <= ts < end:
                        selected = dict(passage)
                        selected["score"] = 1.0
                        return selected
        query = (
            f"{head_text} {tail_text} induced caused associated risk treat increase"
        ).strip()
        results = self.query(query, top_n=top_n)
        if results:
            return results[0]
        return {"text": "", "start": None, "end": None, "score": 0.0}
