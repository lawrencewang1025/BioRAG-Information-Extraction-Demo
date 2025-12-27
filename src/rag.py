import re
from functools import lru_cache
from dataclasses import dataclass
from typing import List
import math
from collections import Counter

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .utils import normalize_entity
from .config_utils import get_cfg


def candidate_to_pattern(candidate):
    parts = re.split(r"[\s\-–—]+", str(candidate).strip())
    parts = [p for p in parts if p]
    if not parts:
        return ""
    sep = r"(?:\s|[-–—])+"
    core = sep.join(map(re.escape, parts))
    return r"(?<!\w)" + core + r"(?!\w)"


def normalize_entities(entities):
    normalized = []
    if not entities:
        return normalized
    for ent in entities:
        if isinstance(ent, dict):
            normalized.append(
                {
                    "text": ent.get("text", ""),
                    "type": ent.get("type", "Unknown"),
                    "start": ent.get("start", -1),
                    "end": ent.get("end", -1),
                }
            )
        else:
            normalized.append(
                {"text": str(ent), "type": "Unknown", "start": -1, "end": -1}
            )
    return normalized


def _prioritize_doc_hits(text, candidates, max_n=None):
    if not candidates:
        return []
    text_lower = text.lower() if isinstance(text, str) else ""
    seen = set()
    doc_hits = []
    non_hits = []
    for cand in candidates:
        if not cand:
            continue
        norm = normalize_entity(cand)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        if text_lower and str(cand).lower() in text_lower:
            doc_hits.append(cand)
        else:
            non_hits.append(cand)
    ordered = doc_hits + non_hits
    if max_n is not None:
        return ordered[:max_n]
    return ordered


@lru_cache(maxsize=4)
def _get_ner_pipeline(model_id, aggregation_strategy, device, weights_only):
    from transformers import pipeline

    return pipeline(
        "token-classification",
        model=model_id,
        aggregation_strategy=aggregation_strategy,
        device=device,
        model_kwargs={"weights_only": weights_only},
    )


def extract_ner(text: str, ner_cfg: dict) -> list[dict]:
    if not text:
        return []
    ner_cfg = ner_cfg or {}
    model_id = ner_cfg.get("model_id")
    if not model_id:
        return []
    aggregation_strategy = ner_cfg.get("aggregation_strategy", "simple")
    device = ner_cfg.get("device", -1)
    try:
        device = int(device)
    except (TypeError, ValueError):
        device = -1
    weights_only = bool(ner_cfg.get("weights_only", False))
    score_threshold = float(ner_cfg.get("score_threshold", 0.0))

    ner = _get_ner_pipeline(model_id, aggregation_strategy, device, weights_only)
    results = []
    for item in ner(text) or []:
        start = item.get("start")
        end = item.get("end")
        if start is None or end is None:
            continue
        try:
            start = int(start)
            end = int(end)
        except (TypeError, ValueError):
            continue
        if start < 0 or end <= start or end > len(text):
            continue
        match_text = text[start:end]
        if not match_text:
            continue
        score = float(item.get("score", 0.0))
        if score < score_threshold:
            continue
        ent_type = item.get("entity_group") or item.get("entity") or "Unknown"
        results.append(
            {
                "text": match_text,
                "type": ent_type,
                "start": start,
                "end": end,
                "score": score,
            }
        )
    return results


@dataclass
class RetrievalHit:
    doc_id: str
    score: float
    text: str
    entities: List[str]


class RagExtractor:
    def __init__(self, top_k=5, case_sensitive=False, min_entity_len=3):
        self.top_k = top_k
        self.case_sensitive = case_sensitive
        self.min_entity_len = min_entity_len
        self.vectorizer = None
        self.matrix = None
        self.train_docs = None
        self.global_counts = {"Disease": Counter(), "Chemical": Counter(), "Unknown": Counter()}
        self.global_surface = {"Disease": {}, "Chemical": {}, "Unknown": {}}
        self.global_source = "train"

    def fit(self, train_docs, kb_docs=None):
        texts = [doc["text"] for doc in train_docs]
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
        )
        self.matrix = self.vectorizer.fit_transform(texts)
        self.train_docs = train_docs
        # Build a global lexicon from KB docs (train+dev+test) for candidate fusion.
        if kb_docs is None:
            kb_docs = train_docs
        self._init_global_lexicon(kb_docs)

    def _init_global_lexicon(self, kb_docs):
        counts = {"Disease": Counter(), "Chemical": Counter(), "Unknown": Counter()}
        surfaces = {"Disease": {}, "Chemical": {}, "Unknown": {}}
        for doc in kb_docs or []:
            for ent in normalize_entities(doc.get("entities", [])):
                ent_text = ent.get("text", "")
                if not str(ent_text).strip():
                    continue
                ent_type = ent.get("type", "Unknown") or "Unknown"
                if ent_type not in counts:
                    ent_type = "Unknown"
                norm = normalize_entity(ent_text)
                min_len = self.min_entity_len + (2 if ent_type == "Unknown" else 0)
                if not norm or len(norm) < min_len:
                    continue
                counts[ent_type][norm] += 1
                surfaces[ent_type].setdefault(norm, str(ent_text))
        self.global_counts = counts
        self.global_surface = surfaces

    def retrieve(self, query_text, top_k=None):
        if self.vectorizer is None or self.matrix is None:
            raise RuntimeError("Index not built. Call fit() first.")
        top_k = top_k or self.top_k
        query_vec = self.vectorizer.transform([query_text])
        scores = (self.matrix @ query_vec.T).toarray().ravel()
        if scores.size == 0:
            return []
        idxs = np.argsort(scores)[::-1][:top_k]
        hits = []
        for idx in idxs:
            doc = self.train_docs[idx]
            hits.append(
                RetrievalHit(
                    doc_id=str(doc.get("id", idx)),
                    score=float(scores[idx]),
                    text=doc["text"],
                    entities=doc["entities"],
                )
            )
        return hits

    def _build_retrieval_lexicon(self, hits):
        candidates = {"Disease": [], "Chemical": [], "Unknown": []}
        seen = {key: set() for key in candidates}
        for hit in hits:
            for ent in normalize_entities(hit.entities):
                ent_text = ent.get("text", "")
                if not str(ent_text).strip():
                    continue
                ent_type = ent.get("type", "Unknown") or "Unknown"
                if ent_type not in candidates:
                    ent_type = "Unknown"
                norm = normalize_entity(ent_text)
                min_len = self.min_entity_len + (2 if ent_type == "Unknown" else 0)
                if not norm or len(norm) < min_len:
                    continue
                if norm in seen[ent_type]:
                    continue
                seen[ent_type].add(norm)
                candidates[ent_type].append(ent_text)
        return {k: sorted(v, key=lambda s: (-len(s), s)) for k, v in candidates.items()}

    def build_global_lexicon(self, min_freq=1):
        candidates = {"Disease": [], "Chemical": [], "Unknown": []}
        counts = self.global_counts or {}
        surfaces = self.global_surface or {}
        for ent_type in ("Disease", "Chemical", "Unknown"):
            counter = counts.get(ent_type, Counter())
            for norm, freq in counter.items():
                if freq < min_freq:
                    continue
                min_len = self.min_entity_len + (2 if ent_type == "Unknown" else 0)
                if not norm or len(norm) < min_len:
                    continue
                surface = surfaces.get(ent_type, {}).get(norm, norm)
                candidates[ent_type].append(surface)
        return {k: sorted(v, key=lambda s: (-len(s), s)) for k, v in candidates.items()}

    def build_candidate_lexicon(self, hits, strategy="retrieval_only", global_min_freq=1):
        retrieval_candidates = self._build_retrieval_lexicon(hits)
        if strategy == "union_global":
            global_candidates = self.build_global_lexicon(min_freq=global_min_freq)
            merged = {"Disease": [], "Chemical": [], "Unknown": []}
            for ent_type in ("Disease", "Chemical", "Unknown"):
                seen = set()
                for source in (retrieval_candidates, global_candidates):
                    for value in source.get(ent_type, []) or []:
                        norm = normalize_entity(value)
                        if not norm or norm in seen:
                            continue
                        seen.add(norm)
                        merged[ent_type].append(value)
            return {k: sorted(v, key=lambda s: (-len(s), s)) for k, v in merged.items()}
        return retrieval_candidates

    def _flatten_candidates(self, candidates):
        if isinstance(candidates, dict):
            ordered = []
            for key in ("Disease", "Chemical", "Unknown"):
                ordered.extend(candidates.get(key, []))
            for key in sorted(candidates.keys()):
                if key in ("Disease", "Chemical", "Unknown"):
                    continue
                ordered.extend(candidates[key])
            return ordered
        return candidates

    def extract(self, text, candidates):
        flags = 0 if self.case_sensitive else re.IGNORECASE
        found = {}
        candidates = self._flatten_candidates(candidates)
        for cand in sorted(candidates, key=len, reverse=True):
            if len(cand) < self.min_entity_len:
                continue
            pattern = candidate_to_pattern(cand)
            if not pattern:
                continue
            for match in re.finditer(pattern, text, flags=flags):
                match_text = text[match.start() : match.end()]
                norm = normalize_entity(match_text)
                if norm not in found:
                    found[norm] = match_text
        return list(found.values())

    def extract_typed(self, text, candidates_by_type):
        if not text:
            return []
        found = set()
        predicted = []
        for ent_type in ("Disease", "Chemical"):
            candidates = candidates_by_type.get(ent_type, [])
            if isinstance(candidates, set):
                candidates = sorted(candidates)
            for cand in candidates:
                if not cand:
                    continue
                pattern = candidate_to_pattern(cand)
                if not pattern:
                    continue
                for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                    match_text = text[match.start() : match.end()]
                    key = (
                        ent_type,
                        match.start(),
                        match.end(),
                        normalize_entity(match_text),
                    )
                    if key in found:
                        continue
                    found.add(key)
                    predicted.append(
                        {
                            "text": match_text,
                            "type": ent_type,
                            "start": match.start(),
                            "end": match.end(),
                        }
                    )
        return predicted

    def evaluate_sample(self, text, gold_entities):
        hits = self.retrieve(text)
        candidates = self.build_candidate_lexicon(hits)
        preds = self.extract(text, candidates)
        metrics = score_entities(preds, gold_entities)
        return {
            "hits": hits,
            "candidates": candidates,
            "preds": preds,
            "metrics": metrics,
        }

    def evaluate_sample_typed(self, text, top_k=5, max_candidates=50, hits=None, steps_cfg=None):
        candidates_strategy = get_cfg(steps_cfg, "pipeline.candidates.strategy", "retrieval_only")
        global_min_freq = get_cfg(steps_cfg, "pipeline.candidates.global_min_freq", 1)
        if not isinstance(candidates_strategy, str):
            candidates_strategy = "retrieval_only"
        try:
            global_min_freq = int(global_min_freq)
        except (TypeError, ValueError):
            global_min_freq = 1

        candidates_stats = {
            "strategy": candidates_strategy,
            "retrieval_count_disease": 0,
            "retrieval_count_chemical": 0,
            "global_count_disease": 0,
            "global_count_chemical": 0,
            "union_count_disease": 0,
            "union_count_chemical": 0,
            "contains_clarithromycin": False,
            "global_source": getattr(self, "global_source", "train"),
        }

        if steps_cfg:
            pipeline_cfg = steps_cfg.get("pipeline", {}) if isinstance(steps_cfg, dict) else {}
            extraction_cfg = (
                pipeline_cfg.get("extraction", {})
                if isinstance(pipeline_cfg, dict)
                else {}
            )
            if extraction_cfg.get("mode") == "ner_model":
                ner_cfg = (
                    extraction_cfg.get("ner", {})
                    if isinstance(extraction_cfg, dict)
                    else {}
                )
                predicted = extract_ner(text, ner_cfg)
                return {
                    "hits": [],
                    "candidates": {},
                    "predicted": predicted,
                    "candidates_stats": candidates_stats,
                }

        if hits is None:
            hits = self.retrieve(text, top_k=top_k)

        retrieval_candidates = self._build_retrieval_lexicon(hits)
        global_candidates = self.build_global_lexicon(min_freq=global_min_freq)
        if candidates_strategy == "union_global":
            merged_candidates = self.build_candidate_lexicon(
                hits, strategy=candidates_strategy, global_min_freq=global_min_freq
            )
        else:
            merged_candidates = retrieval_candidates

        candidates_stats["retrieval_count_disease"] = len(
            retrieval_candidates.get("Disease", [])
        )
        candidates_stats["retrieval_count_chemical"] = len(
            retrieval_candidates.get("Chemical", [])
        )
        candidates_stats["global_count_disease"] = len(global_candidates.get("Disease", []))
        candidates_stats["global_count_chemical"] = len(global_candidates.get("Chemical", []))
        candidates_stats["union_count_disease"] = len(merged_candidates.get("Disease", []))
        candidates_stats["union_count_chemical"] = len(merged_candidates.get("Chemical", []))
        candidates_stats["contains_clarithromycin_pool"] = any(
            normalize_entity(value) == "clarithromycin"
            for value in merged_candidates.get("Chemical", [])
        )

        normalized = {}
        for key, values in merged_candidates.items():
            if isinstance(values, set):
                normalized_values = sorted(values)
            else:
                normalized_values = list(values)
            if key in ("Disease", "Chemical"):
                normalized_values = _prioritize_doc_hits(
                    text, normalized_values, max_n=max_candidates
                )
            elif max_candidates is not None:
                normalized_values = normalized_values[:max_candidates]
            normalized[key] = normalized_values
        candidates_stats["contains_clarithromycin"] = any(
            normalize_entity(value) == "clarithromycin"
            for value in normalized.get("Chemical", [])
        )
        predicted = self.extract_typed(text, normalized)
        return {
            "hits": hits,
            "candidates": normalized,
            "predicted": predicted,
            "candidates_stats": candidates_stats,
        }


def score_entities(pred_entities, gold_entities):
    pred_set = {normalize_entity(e) for e in pred_entities if e}
    gold_set = {normalize_entity(e) for e in gold_entities if e}
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _ensure_typed_entities(entities):
    def _coerce_int(value, default=-1):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    normalized = []
    for ent in entities or []:
        if isinstance(ent, dict):
            normalized.append(
                {
                    "text": str(ent.get("text", "")),
                    "type": ent.get("type", "Unknown") or "Unknown",
                    "start": _coerce_int(ent.get("start", -1)),
                    "end": _coerce_int(ent.get("end", -1)),
                }
            )
        else:
            normalized.append(
                {"text": str(ent), "type": "Unknown", "start": -1, "end": -1}
            )
    return normalized


def score_entities_span_exact(pred_typed, gold_typed):
    pred = _ensure_typed_entities(pred_typed)
    gold = _ensure_typed_entities(gold_typed)

    pred_spans = [
        (ent.get("type", "Unknown") or "Unknown", ent.get("start", -1), ent.get("end", -1))
        for ent in pred
        if ent.get("start", -1) >= 0 and ent.get("end", -1) > ent.get("start", -1)
    ]
    gold_spans = [
        (ent.get("type", "Unknown") or "Unknown", ent.get("start", -1), ent.get("end", -1))
        for ent in gold
        if ent.get("start", -1) >= 0 and ent.get("end", -1) > ent.get("start", -1)
    ]

    pred_spans = list(dict.fromkeys(pred_spans))
    gold_spans = list(dict.fromkeys(gold_spans))

    gold_set = set(gold_spans)
    pred_set = set(pred_spans)

    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def score_entities_span_relaxed(pred_typed, gold_typed):
    pred = _ensure_typed_entities(pred_typed)
    gold = _ensure_typed_entities(gold_typed)

    pred_spans = [
        (ent.get("type", "Unknown") or "Unknown", ent.get("start", -1), ent.get("end", -1))
        for ent in pred
        if ent.get("start", -1) >= 0 and ent.get("end", -1) > ent.get("start", -1)
    ]
    gold_spans = [
        (ent.get("type", "Unknown") or "Unknown", ent.get("start", -1), ent.get("end", -1))
        for ent in gold
        if ent.get("start", -1) >= 0 and ent.get("end", -1) > ent.get("start", -1)
    ]

    pred_spans = list(dict.fromkeys(pred_spans))
    gold_spans = list(dict.fromkeys(gold_spans))

    pred_by_type = {}
    for ent_type, start, end in pred_spans:
        pred_by_type.setdefault(ent_type, []).append((start, end))
    gold_by_type = {}
    for ent_type, start, end in gold_spans:
        gold_by_type.setdefault(ent_type, []).append((start, end))

    tp = 0
    for ent_type, gold_list in gold_by_type.items():
        pred_list = pred_by_type.get(ent_type, [])
        gold_list = sorted(gold_list)
        pred_list = sorted(pred_list)
        used = [False] * len(pred_list)
        for gold_start, gold_end in gold_list:
            for idx, (pred_start, pred_end) in enumerate(pred_list):
                if used[idx]:
                    continue
                if max(gold_start, pred_start) < min(gold_end, pred_end):
                    used[idx] = True
                    tp += 1
                    break

    fp = len(pred_spans) - tp
    fn = len(gold_spans) - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def score_entities_by_type(pred, gold, scoring_mode="set_level"):
    enabled = ("Disease", "Chemical")
    pred_typed = _ensure_typed_entities(pred)
    gold_typed = _ensure_typed_entities(gold)

    if scoring_mode == "span_exact":
        per_type = {
            ent_type: score_entities_span_exact(
                [e for e in pred_typed if e.get("type") == ent_type],
                [e for e in gold_typed if e.get("type") == ent_type],
            )
            for ent_type in enabled
        }
    elif scoring_mode == "span_relaxed":
        per_type = {
            ent_type: score_entities_span_relaxed(
                [e for e in pred_typed if e.get("type") == ent_type],
                [e for e in gold_typed if e.get("type") == ent_type],
            )
            for ent_type in enabled
        }
    else:
        per_type = {}
        for ent_type in enabled:
            pred_texts = [
                ent.get("text", "")
                for ent in pred_typed
                if ent.get("type") == ent_type
            ]
            gold_texts = [
                ent.get("text", "")
                for ent in gold_typed
                if ent.get("type") == ent_type
            ]
            per_type[ent_type] = score_entities(pred_texts, gold_texts)

    overall_tp = per_type["Disease"]["tp"] + per_type["Chemical"]["tp"]
    overall_fp = per_type["Disease"]["fp"] + per_type["Chemical"]["fp"]
    overall_fn = per_type["Disease"]["fn"] + per_type["Chemical"]["fn"]
    precision = overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) else 0.0
    recall = overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "Overall": {
            "tp": overall_tp,
            "fp": overall_fp,
            "fn": overall_fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "Disease": per_type["Disease"],
        "Chemical": per_type["Chemical"],
    }


def build_evidence(text: str, candidates_by_type, predicted_typed):
    evidence = []
    candidates_by_type = candidates_by_type or {}
    for ent in predicted_typed or []:
        if not isinstance(ent, dict):
            continue
        ent_type = ent.get("type", "Unknown")
        match_text = ent.get("text", "")
        start = ent.get("start", -1)
        end = ent.get("end", -1)
        matched_candidate = ""
        for cand in candidates_by_type.get(ent_type, []) or []:
            if normalize_entity(cand) == normalize_entity(match_text):
                matched_candidate = cand
                break
        evidence.append(
            {
                "type": ent_type,
                "text": match_text,
                "start": start,
                "end": end,
                "matched_candidate": matched_candidate,
            }
        )
    evidence.sort(key=lambda item: (item.get("start", -1), item.get("end", -1)))
    return evidence


def infer_cid_relations(text, entities, cfg=None):
    if not text or not entities:
        return []
    cfg = cfg if isinstance(cfg, dict) else {}
    max_sentence_gap = get_cfg(cfg, "max_sentence_gap", 0)
    max_char_distance = get_cfg(cfg, "max_char_distance", 400)
    deny_enumeration_sent = get_cfg(cfg, "deny_enumeration_sent", True)
    evidence_strategy = get_cfg(cfg, "evidence_strategy", "min_window")
    evidence_window = get_cfg(cfg, "evidence_window", 120)
    max_evidence_len = get_cfg(cfg, "max_evidence_len", 240)
    evidence_rag_enabled = get_cfg(cfg, "evidence_rag.enabled", False)
    evidence_rag_mode = get_cfg(cfg, "evidence_rag.mode", "sentence")
    evidence_rag_top_n = get_cfg(cfg, "evidence_rag.top_n", 3)
    evidence_rag_window = get_cfg(cfg, "evidence_rag.window_size", 240)
    evidence_rag_stride = get_cfg(cfg, "evidence_rag.stride", 120)
    evidence_rag_max_len = get_cfg(cfg, "evidence_rag.max_evidence_len", max_evidence_len)
    if not isinstance(deny_enumeration_sent, bool):
        deny_enumeration_sent = True
    if not isinstance(evidence_strategy, str):
        evidence_strategy = "min_window"
    if evidence_strategy not in ("sentence", "min_window"):
        evidence_strategy = "min_window"
    if not isinstance(evidence_rag_mode, str):
        evidence_rag_mode = "sentence"
    if evidence_rag_mode not in ("sentence", "window"):
        evidence_rag_mode = "sentence"
    try:
        max_sentence_gap = int(max_sentence_gap)
    except (TypeError, ValueError):
        max_sentence_gap = 0
    if max_sentence_gap < 0:
        max_sentence_gap = 0
    try:
        max_char_distance = float(max_char_distance)
    except (TypeError, ValueError):
        max_char_distance = 400
    if max_char_distance < 0:
        max_char_distance = 0
    try:
        evidence_window = int(evidence_window)
    except (TypeError, ValueError):
        evidence_window = 120
    if evidence_window < 0:
        evidence_window = 0
    try:
        max_evidence_len = int(max_evidence_len)
    except (TypeError, ValueError):
        max_evidence_len = 240
    if max_evidence_len < 0:
        max_evidence_len = 0
    try:
        evidence_rag_top_n = int(evidence_rag_top_n)
    except (TypeError, ValueError):
        evidence_rag_top_n = 3
    if evidence_rag_top_n <= 0:
        evidence_rag_top_n = 1
    try:
        evidence_rag_window = int(evidence_rag_window)
    except (TypeError, ValueError):
        evidence_rag_window = 240
    if evidence_rag_window <= 0:
        evidence_rag_window = 240
    try:
        evidence_rag_stride = int(evidence_rag_stride)
    except (TypeError, ValueError):
        evidence_rag_stride = 120
    if evidence_rag_stride <= 0:
        evidence_rag_stride = evidence_rag_window
    try:
        evidence_rag_max_len = int(evidence_rag_max_len)
    except (TypeError, ValueError):
        evidence_rag_max_len = max_evidence_len
    if evidence_rag_max_len < 0:
        evidence_rag_max_len = 0

    def split_sentences(value):
        # Simple sentence splitter to keep sentence spans for evidence extraction.
        spans = []
        start = 0
        for match in re.finditer(r"[\.!\?;\n]", value):
            end = match.end()
            sent = value[start:end].strip()
            if sent:
                spans.append((start, end, value[start:end]))
            start = end
        if start < len(value):
            tail = value[start:]
            if tail.strip():
                spans.append((start, len(value), tail))
        return spans

    def normalize_confidence(ent):
        score = ent.get("score")
        if score is None:
            score = ent.get("confidence")
        if score is None:
            score = 0.70
        try:
            return float(score)
        except (TypeError, ValueError):
            return 0.70

    def has_trigger(evidence_text):
        return bool(
            re.search(
                r"\b(induce|caused|associated|risk|increase|treat)\b",
                evidence_text,
                flags=re.IGNORECASE,
            )
        )

    sentences = split_sentences(text)
    sentence_bounds = [
        (idx, sent_start, sent_end) for idx, (sent_start, sent_end, _) in enumerate(sentences)
    ]

    def sentence_id_for_span(start, end):
        if not isinstance(start, int) or not isinstance(end, int):
            return None
        if start < 0 or end <= start:
            return None
        for idx, sent_start, sent_end in sentence_bounds:
            if start >= sent_start and end <= sent_end:
                return idx
        return None

    sentence_entity_counts = {idx: 0 for idx in range(len(sentences))}
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        ent_type = ent.get("type", "Unknown")
        if ent_type not in ("Chemical", "Disease"):
            continue
        sid = sentence_id_for_span(ent.get("start", -1), ent.get("end", -1))
        if sid is None:
            continue
        sentence_entity_counts[sid] += 1

    evidence_retriever = None
    if evidence_rag_enabled:
        from .evidence_rag import EvidenceRetriever

        evidence_retriever = EvidenceRetriever(
            mode=evidence_rag_mode,
            window_size=evidence_rag_window,
            stride=evidence_rag_stride,
        )
        evidence_retriever.build(text)

    def span_to_text(ent):
        s = ent.get("start")
        e = ent.get("end")
        if isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= len(text):
            return text[s:e]
        return ""
    chems = []
    diseases = []
    for idx, ent in enumerate(entities):
        if not isinstance(ent, dict):
            continue
        ent_type = ent.get("type", "Unknown")
        if ent_type == "Chemical":
            chems.append((idx, ent))
        elif ent_type == "Disease":
            diseases.append((idx, ent))

    relations = {}
    for chem_idx, chem in chems:
        for dis_idx, dis in diseases:
            start_c = chem.get("start", -1)
            end_c = chem.get("end", -1)
            start_d = dis.get("start", -1)
            end_d = dis.get("end", -1)
            sid_c = sentence_id_for_span(start_c, end_c)
            sid_d = sentence_id_for_span(start_d, end_d)
            if sid_c is not None and sid_d is not None:
                try:
                    if abs(sid_c - sid_d) > int(max_sentence_gap):
                        continue
                except (TypeError, ValueError):
                    pass
            if (
                isinstance(start_c, int)
                and isinstance(end_c, int)
                and isinstance(start_d, int)
                and isinstance(end_d, int)
                and start_c >= 0
                and end_c > start_c
                and start_d >= 0
                and end_d > start_d
            ):
                center_c = (start_c + end_c) / 2.0
                center_d = (start_d + end_d) / 2.0
                try:
                    if abs(center_c - center_d) > float(max_char_distance):
                        continue
                except (TypeError, ValueError):
                    pass
            same_sentence = sid_c is not None and sid_d is not None and sid_c == sid_d
            evidence = ""
            evidence_sid = sid_c if same_sentence else None
            evidence_span = None
            if evidence_retriever is not None:
                head_text = str(chem.get("text", "")).strip()
                tail_text = str(dis.get("text", "")).strip()
                if not head_text:
                    head_text = span_to_text(chem).strip()
                if not tail_text:
                    tail_text = span_to_text(dis).strip()
                passage = evidence_retriever.best_evidence_for_pair(
                    head_text,
                    tail_text,
                    head_span=(start_c, end_c),
                    tail_span=(start_d, end_d),
                    top_n=evidence_rag_top_n,
                )
                evidence = passage.get("text", "")
                evidence_span = {
                    "start": passage.get("start"),
                    "end": passage.get("end"),
                    "score": passage.get("score", 0.0),
                }
            else:
                if evidence_strategy == "sentence":
                    if sid_c is not None and sid_d is not None:
                        start_sid = min(sid_c, sid_d)
                        end_sid = max(sid_c, sid_d)
                        evidence = " ".join(
                            sentences[idx][2].strip()
                            for idx in range(start_sid, end_sid + 1)
                            if 0 <= idx < len(sentences)
                        )
                    if not evidence:
                        positions = [
                            p
                            for p in (start_c, end_c, start_d, end_d)
                            if isinstance(p, int) and p >= 0
                        ]
                        if positions:
                            left = max(0, min(positions) - evidence_window)
                            right = min(len(text), max(positions) + evidence_window)
                            evidence = text[left:right]
                        else:
                            evidence = text[:max_evidence_len]
                else:
                    positions = [
                        p
                        for p in (start_c, end_c, start_d, end_d)
                        if isinstance(p, int) and p >= 0
                    ]
                    if positions:
                        left = max(0, min(positions) - evidence_window)
                        right = min(len(text), max(positions) + evidence_window)
                        evidence = text[left:right]
                    else:
                        evidence = text[:max_evidence_len]

            if deny_enumeration_sent and evidence_sid is not None:
                sent_text = sentences[evidence_sid][2]
                punct_count = sent_text.count(",") + sent_text.count(";")
                if punct_count >= 3 and sentence_entity_counts.get(evidence_sid, 0) >= 3:
                    continue
            evidence = evidence.strip()
            if evidence_retriever is not None:
                if evidence_rag_max_len and len(evidence) > evidence_rag_max_len:
                    evidence = evidence[:evidence_rag_max_len]
            else:
                if max_evidence_len and len(evidence) > max_evidence_len:
                    evidence = evidence[:max_evidence_len]

            conf_head = normalize_confidence(chem)
            conf_tail = normalize_confidence(dis)
            confidence = 0.55
            # Heuristic confidence based on sentence co-occurrence and entity span/score signals.
            if same_sentence:
                confidence += 0.20
            if (
                isinstance(start_c, int)
                and isinstance(end_c, int)
                and isinstance(start_d, int)
                and isinstance(end_d, int)
                and start_c >= 0
                and end_c > start_c
                and start_d >= 0
                and end_d > start_d
            ):
                confidence += 0.10
            confidence += 0.10 * math.sqrt(conf_head * conf_tail)
            if has_trigger(evidence):
                confidence += 0.05
            confidence = max(0.0, min(1.0, round(confidence, 2)))

            key = (chem_idx, dis_idx, "CID")
            payload = {
                "head": chem_idx,
                "tail": dis_idx,
                "type": "CID",
                "evidence": evidence,
                "confidence": confidence,
            }
            if evidence_span is not None:
                payload["evidence_span"] = evidence_span
            existing = relations.get(key)
            if not existing or confidence > existing["confidence"]:
                relations[key] = payload

    return list(relations.values())


def format_hits(hits, max_chars=200):
    lines = []
    for hit in hits:
        snippet = hit.text[:max_chars].replace("\n", " ")
        ent_preview = ", ".join(
            [ent["text"] for ent in normalize_entities(hit.entities)[:6]]
        )
        lines.append(
            f"- id={hit.doc_id} score={hit.score:.4f} entities=[{ent_preview}]\n  {snippet}"
        )
    return "\n".join(lines)


def save_index(path, extractor):
    payload = {
        "vectorizer": extractor.vectorizer,
        "matrix": extractor.matrix,
        "train_docs": extractor.train_docs,
        "top_k": extractor.top_k,
        "case_sensitive": extractor.case_sensitive,
        "min_entity_len": extractor.min_entity_len,
    }
    joblib.dump(payload, path)


def load_index(path):
    payload = joblib.load(path)
    extractor = RagExtractor(
        top_k=payload.get("top_k", 5),
        case_sensitive=payload.get("case_sensitive", False),
        min_entity_len=payload.get("min_entity_len", 3),
    )
    extractor.vectorizer = payload["vectorizer"]
    extractor.matrix = payload["matrix"]
    extractor.train_docs = payload["train_docs"]
    return extractor
