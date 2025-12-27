from functools import lru_cache
from copy import deepcopy
import csv
import json
import re
import sys
import time
import traceback
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import gradio as gr

from src.data import load_bio_dataset, resolve_processed_dir
from src.config_utils import get_cfg
from src.export_utils import collect_run_metadata, save_result_jsonl
from src.mesh_kb import build_mesh_lexicon, link_entities_to_mesh
from src.evidence_rag import split_passages
from src.rag import (
    RagExtractor,
    format_hits,
    load_index,
    normalize_entities,
    score_entities_by_type,
    build_evidence,
    infer_cid_relations,
)
from src.eval_relations import score_relations
from src.utils import load_yaml, resolve_index_path

CONFIG_PATH = "config/settings.yaml"
STEPS_PATH = "config/steps.yaml"
INDEX_DIR = "artifacts"
PROCESSED_DIR = "data/processed"


@lru_cache(maxsize=1)
def load_config():
    return load_yaml(CONFIG_PATH)


@lru_cache(maxsize=1)
def load_docs():
    cfg = load_config()
    dataset_cfg = cfg["dataset"]
    dataset_config = dataset_cfg.get("config")
    processed_dir = resolve_processed_dir(PROCESSED_DIR, dataset_cfg["name"])
    return load_bio_dataset(
        dataset_cfg["name"],
        dataset_cfg["cache_dir"],
        tokens_field=dataset_cfg.get("tokens_field", "tokens"),
        tags_field=dataset_cfg.get("tags_field", "ner_tags"),
        id2label=dataset_cfg.get("id2label"),
        processed_dir=processed_dir,
        trust_remote_code=dataset_cfg.get("trust_remote_code", False),
        dataset_config=dataset_config,
    )


@lru_cache(maxsize=1)
def load_extractor():
    cfg = load_config()
    dataset_cfg = cfg["dataset"]
    retrieval_cfg = cfg["retrieval"]
    extraction_cfg = cfg["extraction"]
    index_path = resolve_index_path(INDEX_DIR, dataset_cfg["name"])
    docs = load_docs()
    train_docs = docs.get("train", []) if isinstance(docs, dict) else []
    kb_docs = train_docs
    if index_path.exists():
        extractor = load_index(index_path)
        extractor._init_global_lexicon(kb_docs)
        extractor.global_source = "train"
        return extractor
    if retrieval_cfg.get("max_train"):
        train_docs = train_docs[: retrieval_cfg["max_train"]]

    extractor = RagExtractor(
        top_k=retrieval_cfg["top_k"],
        case_sensitive=extraction_cfg["case_sensitive"],
        min_entity_len=extraction_cfg["min_entity_len"],
    )
    extractor.fit(train_docs, kb_docs=kb_docs)
    extractor.global_source = "train"
    return extractor


@lru_cache(maxsize=1)
def load_extractor_full():
    cfg = load_config()
    dataset_cfg = cfg["dataset"]
    retrieval_cfg = cfg["retrieval"]
    extraction_cfg = cfg["extraction"]
    index_path = resolve_index_path(INDEX_DIR, dataset_cfg["name"])
    docs = load_docs()
    train_docs = docs.get("train", []) if isinstance(docs, dict) else []
    kb_docs = []
    if isinstance(docs, dict):
        for split in ("train", "validation", "dev", "test"):
            kb_docs.extend(docs.get(split, []) or [])
    if not kb_docs:
        kb_docs = train_docs
    if index_path.exists():
        extractor = load_index(index_path)
        extractor._init_global_lexicon(kb_docs)
        extractor.global_source = "full_corpus"
        return extractor
    if retrieval_cfg.get("max_train"):
        train_docs = train_docs[: retrieval_cfg["max_train"]]
    extractor = RagExtractor(
        top_k=retrieval_cfg["top_k"],
        case_sensitive=extraction_cfg["case_sensitive"],
        min_entity_len=extraction_cfg["min_entity_len"],
    )
    extractor.fit(train_docs, kb_docs=kb_docs)
    extractor.global_source = "full_corpus"
    return extractor


@lru_cache(maxsize=1)
def load_mesh_lexicon(min_freq=2):
    docs = load_docs()
    train_docs = docs.get("train", []) if isinstance(docs, dict) else []
    return build_mesh_lexicon(train_docs, min_freq=min_freq)


def load_steps_text():
    path = Path(STEPS_PATH)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def save_steps_text(text):
    Path(STEPS_PATH).write_text(text, encoding="utf-8")
    return "Saved."


def load_sample(idx):
    try:
        docs = load_docs()
        test_docs = docs["test"]
        if idx is None:
            return "", [], [], ""
        idx = int(idx)
        idx = max(0, min(idx, len(test_docs) - 1))
        sample = test_docs[idx]
        return sample["text"], sample["entities"], sample.get("relations", []), ""
    except Exception as exc:
        _log_ui_error(exc)
        return "", [], [], f"Error: {exc}"


def _format_candidates(candidates, max_items=50):
    preview = candidates[:max_items]
    remaining = max(0, len(candidates) - len(preview))
    tail = f"\n... ({remaining} more)" if remaining else ""
    return "\n".join(preview) + tail


def _normalize_text(text):
    text = str(text).strip().lower()
    text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text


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
        norm = _normalize_text(str(cand))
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


def _ensure_entities(entities):
    normalized = []
    for ent in entities or []:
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


@lru_cache(maxsize=4)
def _build_global_candidates(min_entity_len=0, min_freq=1):
    docs = load_docs()
    train_docs = docs.get("train", [])
    buckets = {"Disease": {}, "Chemical": {}, "Unknown": {}}
    for doc in train_docs:
        for ent in _ensure_entities(doc.get("entities")):
            ent_type = ent.get("type", "Unknown")
            if ent_type not in ("Disease", "Chemical"):
                continue
            text = str(ent.get("text", "")).strip()
            if not text:
                continue
            if min_entity_len and len(text) < min_entity_len:
                continue
            norm = _normalize_text(text)
            if not norm:
                continue
            entry = buckets[ent_type].setdefault(norm, {"text": text, "count": 0})
            entry["count"] += 1
            if len(text) > len(entry["text"]):
                entry["text"] = text
    output = {"Disease": [], "Chemical": [], "Unknown": []}
    for key in ("Disease", "Chemical"):
        values = [
            item["text"]
            for item in buckets[key].values()
            if item["count"] >= min_freq
        ]
        output[key] = sorted(values, key=lambda s: (-len(s), s))
    return output


def _group_entities_by_type(entities):
    grouped = {"Disease": [], "Chemical": []}
    for ent in _ensure_entities(entities):
        ent_type = ent.get("type", "Unknown")
        if ent_type in grouped:
            start = ent.get("start", -1)
            end = ent.get("end", -1)
            label = ent.get("text", "")
            if start >= 0 and end >= 0:
                label = f"{label} [{start},{end}]"
            grouped[ent_type].append(label)
    return grouped


def format_relations_table(pred_relations, pred_entities):
    rows = []
    options = []
    if not isinstance(pred_relations, list):
        return rows, options
    entities = pred_entities if isinstance(pred_entities, list) else []
    for idx, rel in enumerate(pred_relations):
        if not isinstance(rel, dict):
            continue
        head_text = ""
        tail_text = ""
        head_idx = rel.get("head")
        tail_idx = rel.get("tail")
        if isinstance(head_idx, int) and 0 <= head_idx < len(entities):
            head = entities[head_idx]
            if isinstance(head, dict):
                head_text = head.get("text", "")
        if isinstance(tail_idx, int) and 0 <= tail_idx < len(entities):
            tail = entities[tail_idx]
            if isinstance(tail, dict):
                tail_text = tail.get("text", "")
        confidence = rel.get("confidence", "")
        conf_value = confidence
        conf_label = ""
        try:
            conf_value = float(confidence)
            conf_label = f"{conf_value:.2f}"
        except (TypeError, ValueError):
            conf_value = confidence
            conf_label = str(confidence)
        evidence = rel.get("evidence", "")
        if evidence is None:
            evidence = ""
        rows.append(
            [
                head_text,
                tail_text,
                conf_value,
                str(evidence)[:120],
            ]
        )
        rel_type = rel.get("type", "CID")
        options.append(f"{idx}: {rel_type} ({conf_label})")
    return rows, options


def filter_relations(pred_relations, min_conf):
    filtered = []
    try:
        min_conf = float(min_conf)
    except (TypeError, ValueError):
        min_conf = 0.0
    for rel in pred_relations or []:
        if not isinstance(rel, dict):
            continue
        conf = rel.get("confidence", 0.0)
        try:
            conf_val = float(conf)
        except (TypeError, ValueError):
            conf_val = 0.0
        if conf_val >= min_conf:
            filtered.append(rel)
    return filtered


def _log_ui_error(exc):
    log_dir = Path("artifacts/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "ui_errors.log"
    timestamp = datetime.datetime.utcnow().isoformat() + "Z"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{timestamp}] {exc}\n")
        handle.write(traceback.format_exc())
        handle.write("\n")


def _score_by_type(gold_entities, pred_entities):
    enabled = ("Disease", "Chemical")
    gold = _ensure_entities(gold_entities)
    pred = _ensure_entities(pred_entities)
    buckets = {t: {"gold": set(), "pred": set()} for t in enabled}

    for ent in gold:
        ent_type = ent.get("type", "Unknown")
        if ent_type in buckets:
            text = _normalize_text(ent.get("text", ""))
            if text:
                buckets[ent_type]["gold"].add(text)
    for ent in pred:
        ent_type = ent.get("type", "Unknown")
        if ent_type in buckets:
            text = _normalize_text(ent.get("text", ""))
            if text:
                buckets[ent_type]["pred"].add(text)

    if not any(buckets[t]["gold"] for t in enabled):
        return None

    def prf(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    results = {}
    for ent_type in enabled:
        gold_set = buckets[ent_type]["gold"]
        pred_set = buckets[ent_type]["pred"]
        tp = len(gold_set & pred_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        results[ent_type] = prf(tp, fp, fn)

    overall_tp = results["Disease"]["tp"] + results["Chemical"]["tp"]
    overall_fp = results["Disease"]["fp"] + results["Chemical"]["fp"]
    overall_fn = results["Disease"]["fn"] + results["Chemical"]["fn"]
    results["overall"] = prf(overall_tp, overall_fp, overall_fn)
    return results


def _score_by_span_exact(gold_entities, pred_entities):
    enabled = ("Disease", "Chemical")
    gold = _ensure_entities(gold_entities)
    pred = _ensure_entities(pred_entities)
    buckets = {t: {"gold": set(), "pred": set()} for t in enabled}
    has_gold_labels = any(ent.get("text", "").strip() for ent in gold)

    for ent in gold:
        ent_type = ent.get("type", "Unknown")
        if ent_type in buckets:
            start = ent.get("start", -1)
            end = ent.get("end", -1)
            if start is None or end is None or start < 0 or end <= start:
                continue
            buckets[ent_type]["gold"].add((start, end))
    for ent in pred:
        ent_type = ent.get("type", "Unknown")
        if ent_type in buckets:
            start = ent.get("start", -1)
            end = ent.get("end", -1)
            if start is None or end is None or start < 0 or end <= start:
                continue
            buckets[ent_type]["pred"].add((start, end))

    if not any(buckets[t]["gold"] for t in enabled):
        return _score_by_type(gold_entities, pred_entities) if has_gold_labels else None

    def prf(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    results = {}
    for ent_type in enabled:
        gold_set = buckets[ent_type]["gold"]
        pred_set = buckets[ent_type]["pred"]
        tp = len(gold_set & pred_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        results[ent_type] = prf(tp, fp, fn)

    overall_tp = results["Disease"]["tp"] + results["Chemical"]["tp"]
    overall_fp = results["Disease"]["fp"] + results["Chemical"]["fp"]
    overall_fn = results["Disease"]["fn"] + results["Chemical"]["fn"]
    results["overall"] = prf(overall_tp, overall_fp, overall_fn)
    return results


def _score_by_span_relaxed(gold_entities, pred_entities):
    enabled = ("Disease", "Chemical")
    gold = _ensure_entities(gold_entities)
    pred = _ensure_entities(pred_entities)
    buckets = {t: {"gold": [], "pred": []} for t in enabled}
    has_gold_labels = any(ent.get("text", "").strip() for ent in gold)

    for ent in gold:
        ent_type = ent.get("type", "Unknown")
        if ent_type in buckets:
            start = ent.get("start", -1)
            end = ent.get("end", -1)
            if start is None or end is None or start < 0 or end <= start:
                continue
            buckets[ent_type]["gold"].append((start, end))
    for ent in pred:
        ent_type = ent.get("type", "Unknown")
        if ent_type in buckets:
            start = ent.get("start", -1)
            end = ent.get("end", -1)
            if start is None or end is None or start < 0 or end <= start:
                continue
            buckets[ent_type]["pred"].append((start, end))

    if not any(buckets[t]["gold"] for t in enabled):
        return _score_by_type(gold_entities, pred_entities) if has_gold_labels else None

    def prf(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    def overlaps(span_a, span_b):
        return max(span_a[0], span_b[0]) < min(span_a[1], span_b[1])

    results = {}
    for ent_type in enabled:
        gold_spans = sorted(buckets[ent_type]["gold"])
        pred_spans = sorted(buckets[ent_type]["pred"])
        used = [False] * len(pred_spans)
        matched = 0
        # Deterministic greedy match: iterate gold spans in order and take the first overlapping pred.
        for gold_span in gold_spans:
            for idx, pred_span in enumerate(pred_spans):
                if used[idx]:
                    continue
                if overlaps(gold_span, pred_span):
                    used[idx] = True
                    matched += 1
                    break
        tp = matched
        fp = len(pred_spans) - matched
        fn = len(gold_spans) - matched
        results[ent_type] = prf(tp, fp, fn)

    overall_tp = results["Disease"]["tp"] + results["Chemical"]["tp"]
    overall_fp = results["Disease"]["fp"] + results["Chemical"]["fp"]
    overall_fn = results["Disease"]["fn"] + results["Chemical"]["fn"]
    results["overall"] = prf(overall_tp, overall_fp, overall_fn)
    return results


def _format_candidates_by_type(candidates, max_items=50):
    lines = []
    for ent_type in ("Disease", "Chemical"):
        items = candidates.get(ent_type, [])[:max_items]
        lines.append(f"{ent_type} (top {len(items)}):")
        lines.append(", ".join(items) if items else "(none)")
    return "\n".join(lines)


def highlight_text(text: str, predicted_typed: list[dict]) -> str:
    if not text:
        return ""
    spans = []
    for ent in predicted_typed or []:
        if not isinstance(ent, dict):
            continue
        start = ent.get("start", -1)
        end = ent.get("end", -1)
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if start >= 0 and end > start:
            spans.append((start, end))
    spans.sort()
    output = []
    cursor = 0
    last_end = 0
    for start, end in spans:
        if start < last_end:
            continue
        if start > len(text) or end > len(text):
            continue
        output.append(text[cursor:start])
        output.append("[[")
        output.append(text[start:end])
        output.append("]]")
        cursor = end
        last_end = end
    output.append(text[cursor:])
    return "".join(output)


def build_highlight_payload(text: str, entities: list[dict]) -> dict:
    text_value = text if isinstance(text, str) else ""
    highlights = []
    for ent in entities or []:
        if not isinstance(ent, dict):
            continue
        start = ent.get("start", -1)
        end = ent.get("end", -1)
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if start < 0 or end <= start or end > len(text_value):
            continue
        ent_type = ent.get("type", "Unknown") or "Unknown"
        highlights.append({"start": start, "end": end, "entity": ent_type})
    highlights.sort(key=lambda item: item["start"])
    return {"text": text_value, "entities": highlights}


def parse_entity_metrics_text(metrics_text: str) -> list[list]:
    if not isinstance(metrics_text, str) or not metrics_text:
        return []
    rows = []
    for line in metrics_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("Scoring:"):
            continue
        if "Precision=" not in line or "Recall=" not in line or "F1=" not in line:
            continue
        parts = line.split()
        scope = parts[0]
        precision = recall = f1 = None
        for part in parts[1:]:
            if part.startswith("Precision="):
                precision = part.split("=", 1)[1]
            elif part.startswith("Recall="):
                recall = part.split("=", 1)[1]
            elif part.startswith("F1="):
                f1 = part.split("=", 1)[1]
        if scope and precision is not None and recall is not None and f1 is not None:
            rows.append([scope, precision, recall, f1])
    return rows


def parse_relation_metrics_dict(metrics_dict: dict) -> list[list]:
    if not isinstance(metrics_dict, dict) or not metrics_dict:
        return []
    return [
        [
            metrics_dict.get("tp", 0),
            metrics_dict.get("fp", 0),
            metrics_dict.get("fn", 0),
            metrics_dict.get("precision", 0.0),
            metrics_dict.get("recall", 0.0),
            metrics_dict.get("f1", 0.0),
        ]
    ]


def mesh_summary_to_rows(summary: dict) -> list[list]:
    enabled = False
    linked = 0
    total = 0
    source = ""
    min_freq = ""
    if isinstance(summary, dict):
        enabled = summary.get("enabled", False)
        linked = summary.get("linked", 0)
        total = summary.get("total", 0)
        source = summary.get("source", "")
        min_freq = summary.get("min_freq", "")
    return [[enabled, linked, total, source, min_freq]]


def entities_to_rows(entities: list[dict]) -> list[list]:
    rows = []
    for ent in entities or []:
        if not isinstance(ent, dict):
            continue
        ent_type = ent.get("type", "")
        text = ent.get("text", "")
        start = ent.get("start", "")
        end = ent.get("end", "")
        score = ent.get("score", "")
        mesh_db = ""
        mesh_id = ""
        normalized = ent.get("normalized")
        if isinstance(normalized, list) and normalized:
            first = normalized[0]
            if isinstance(first, dict):
                mesh_db = first.get("db_name", "") or ""
                mesh_id = first.get("db_id", "") or ""
        if mesh_id and not mesh_db:
            mesh_db = "MeSH"
        if score is None:
            score = ""
        rows.append([ent_type, text, start, end, mesh_db, mesh_id, score])
    rows.sort(key=lambda r: (str(r[0]), r[2], r[3]))
    return rows


def build_run_summary_rows(trace: dict, result: dict, params: dict) -> list[list]:
    rows = []

    def _add(key, value):
        rows.append([key, "" if value is None else str(value)])

    trace = trace if isinstance(trace, dict) else {}
    result = result if isinstance(result, dict) else {}
    params = params if isinstance(params, dict) else {}

    _add("sample_id", result.get("doc_id"))
    _add("scoring_mode", params.get("scoring_mode"))
    _add("top_k", params.get("top_k"))
    _add("max_candidates", params.get("max_candidates"))
    _add("min_rel_conf", params.get("min_rel_conf"))

    candidates_stats = trace.get("candidates_stats", {})
    if isinstance(candidates_stats, dict):
        _add("candidates.strategy", candidates_stats.get("strategy"))
        _add("candidates.global_source", candidates_stats.get("global_source"))

    steps = trace.get("effective_steps", {})
    if isinstance(steps, dict):
        relations_cfg = steps.get("relations", {}) if isinstance(steps.get("relations", {}), dict) else {}
        _add("relations.enabled", relations_cfg.get("enabled"))

    pred_by_type = result.get("pred_entities_by_type", {})
    if isinstance(pred_by_type, dict):
        _add("pred_entities_count_disease", len(pred_by_type.get("Disease", [])))
        _add("pred_entities_count_chemical", len(pred_by_type.get("Chemical", [])))
    _add("pred_relations_count", len(result.get("pred_relations", []) or []))

    entity_rows = parse_entity_metrics_text(result.get("entity_metrics", ""))
    for scope, precision, recall, f1 in entity_rows:
        if str(scope).lower().startswith("overall"):
            _add("entity_overall_f1", f1)
            break

    relation_metrics = result.get("relation_metrics", {})
    if isinstance(relation_metrics, dict):
        _add("relation_f1", relation_metrics.get("f1"))

    return rows


def build_run_summary_blocks(trace: dict, result: dict, params: dict) -> tuple[str, str, str, str]:
    trace = trace if isinstance(trace, dict) else {}
    result = result if isinstance(result, dict) else {}
    params = params if isinstance(params, dict) else {}

    candidates_stats = trace.get("candidates_stats", {}) if isinstance(trace.get("candidates_stats", {}), dict) else {}
    pred_by_type = result.get("pred_entities_by_type", {}) if isinstance(result.get("pred_entities_by_type", {}), dict) else {}
    pred_rel_count = len(result.get("pred_relations", []) or [])

    raw_entity_metrics = result.get("entity_metrics", "")
    scoring_value = params.get("scoring_mode") or params.get("scoring") or ""
    if isinstance(raw_entity_metrics, dict):
        entity_rows = []
        key_map = {"overall": "Overall", "disease": "Disease", "chemical": "Chemical"}
        for scope in ("Overall", "Disease", "Chemical"):
            metrics = None
            for key in (
                scope,
                scope.lower(),
                scope.capitalize(),
                scope.upper(),
                key_map.get(scope.lower(), ""),
            ):
                if key and key in raw_entity_metrics:
                    metrics = raw_entity_metrics.get(key)
                    break
            if isinstance(metrics, dict):
                entity_rows.append(
                    [
                        scope,
                        metrics.get("precision", 0.0),
                        metrics.get("recall", 0.0),
                        metrics.get("f1", 0.0),
                    ]
                )
    else:
        entity_rows = parse_entity_metrics_text(raw_entity_metrics)

    def _entity_line(scope_name: str) -> str:
        for scope, precision, recall, f1 in entity_rows:
            if str(scope).lower() == scope_name.lower():
                return f"- {scope_name} Precision={precision} Recall={recall} F1={f1}"
        return f"- {scope_name} Precision=n/a Recall=n/a F1=n/a"

    relation_f1 = ""
    relation_metrics = result.get("relation_metrics", {})
    if isinstance(relation_metrics, dict):
        relation_f1 = relation_metrics.get("f1", "")

    config_md = "\n".join(
        [
            "**Config**",
            f"- scoring: {params.get('scoring_mode', '')}",
            f"- top_k: {params.get('top_k', '')}",
            f"- max_candidates: {params.get('max_candidates', '')}",
            f"- min_rel_conf: {params.get('min_rel_conf', '')}",
            f"- candidates.strategy: {candidates_stats.get('strategy', '')}",
        ]
    )
    outputs_md = "\n".join(
        [
            "**Outputs**",
            f"- pred_entities (Disease): {len(pred_by_type.get('Disease', []))}",
            f"- pred_entities (Chemical): {len(pred_by_type.get('Chemical', []))}",
            f"- pred_relations: {pred_rel_count}",
        ]
    )
    quality_md = "\n".join(
        [
            "**Quality**",
            f"- relation_f1: {relation_f1}",
        ]
    )
    entity_metrics_md = "\n".join(
        [
            "### Entity Metrics (Overall/Disease/Chemical P/R/F1)",
            f"- Scoring: {scoring_value}",
            _entity_line("Overall"),
            _entity_line("Disease"),
            _entity_line("Chemical"),
        ]
    )
    return config_md, outputs_md, quality_md, entity_metrics_md


def build_entity_id_map(entities: list[dict]) -> dict:
    mapping = {}
    for ent in entities or []:
        if not isinstance(ent, dict):
            continue
        ent_id = ent.get("id")
        if ent_id is None:
            continue
        mapping[str(ent_id)] = ent.get("text", "") or ""
    return mapping


def gold_relations_to_rows(gold_relations: list[dict], gold_entities: list[dict]) -> list[list]:
    rows = []
    id_map = build_entity_id_map(gold_entities)
    for rel in gold_relations or []:
        if not isinstance(rel, dict):
            continue
        rel_type = rel.get("type", "")
        arg1_id = rel.get("arg1_id")
        arg2_id = rel.get("arg2_id")
        arg1_text = id_map.get(str(arg1_id), "") if arg1_id is not None else ""
        arg2_text = id_map.get(str(arg2_id), "") if arg2_id is not None else ""
        rows.append([rel_type, arg1_text, arg2_text, arg1_id, arg2_id])
    return rows


def fpfn_to_rows(items: list[dict]) -> list[list]:
    rows = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        key = item.get("key", ())
        if isinstance(key, list):
            key = tuple(key)
        if not isinstance(key, tuple):
            key = ()
        rel_type = key[0] if len(key) > 0 else ""
        arg1_text = key[1] if len(key) > 1 else ""
        arg2_text = key[2] if len(key) > 2 else ""
        evidence = item.get("evidence", "") or ""
        rows.append([rel_type, arg1_text, arg2_text, evidence])
    return rows


def pred_relations_to_rows(pred_relations: list[dict], pred_entities: list[dict]) -> list[list]:
    rows = []
    entities = pred_entities if isinstance(pred_entities, list) else []
    for rel in pred_relations or []:
        if not isinstance(rel, dict):
            continue
        rel_type = rel.get("type", "")
        arg1_text = ""
        arg2_text = ""
        head_idx = rel.get("head")
        tail_idx = rel.get("tail")
        if isinstance(head_idx, int) and 0 <= head_idx < len(entities):
            ent = entities[head_idx]
            if isinstance(ent, dict):
                arg1_text = ent.get("text", "")
        if isinstance(tail_idx, int) and 0 <= tail_idx < len(entities):
            ent = entities[tail_idx]
            if isinstance(ent, dict):
                arg2_text = ent.get("text", "")
        if not arg1_text:
            arg1_text = rel.get("arg1_text", "") or rel.get("head_text", "")
        if not arg2_text:
            arg2_text = rel.get("arg2_text", "") or rel.get("tail_text", "")
        confidence = rel.get("confidence", "")
        evidence = rel.get("evidence", "")
        evidence_snip = str(evidence)[:120] if evidence is not None else ""
        rows.append([rel_type, arg1_text, arg2_text, confidence, evidence_snip])
    return rows


def candidates_to_rows(cands: list[str], top_n: int) -> list[list]:
    rows = []
    if not isinstance(cands, list):
        return rows
    try:
        limit = int(top_n)
    except (TypeError, ValueError):
        limit = len(cands)
    if limit < 0:
        limit = 0
    for idx, cand in enumerate(cands[:limit], start=1):
        rows.append([idx, cand])
    return rows


def build_candidates_summary(stats: dict, top_n: int) -> str:
    stats = stats if isinstance(stats, dict) else {}
    try:
        shown = int(top_n)
    except (TypeError, ValueError):
        shown = None
    strategy = stats.get("strategy", "") or "n/a"
    union_d = stats.get("union_count_disease", "")
    union_c = stats.get("union_count_chemical", "")
    showing = f"N={shown}" if shown is not None else "N=all"
    return "\n".join(
        [
            f"**Candidates strategy:** {strategy}",
            f"**Pool sizes:** Disease={union_d} Chemical={union_c}",
            f"**Showing top N:** {showing}",
        ]
    )


def _parse_candidates_text(candidates_text: str) -> dict:
    result = {"Disease": [], "Chemical": []}
    if not isinstance(candidates_text, str) or not candidates_text:
        return result
    lines = candidates_text.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if line.startswith("Disease (top"):
            items_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
            if items_line and items_line != "(none)":
                result["Disease"] = [item.strip() for item in items_line.split(",") if item.strip()]
            idx += 2
            continue
        if line.startswith("Chemical (top"):
            items_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
            if items_line and items_line != "(none)":
                result["Chemical"] = [item.strip() for item in items_line.split(",") if item.strip()]
            idx += 2
            continue
        idx += 1
    return result


def by_type_spans_to_rows(grouped: dict) -> list[list]:
    rows = []
    if not isinstance(grouped, dict):
        return rows
    for ent_type, items in grouped.items():
        if not isinstance(items, (list, tuple)):
            continue
        for item in items:
            if not isinstance(item, str):
                continue
            if "[" not in item or "]" not in item:
                continue
            text_part, span_part = item.rsplit("[", 1)
            span_part = span_part.rstrip("]")
            if "," not in span_part:
                continue
            start_str, end_str = span_part.split(",", 1)
            try:
                start = int(start_str.strip())
                end = int(end_str.strip())
            except (TypeError, ValueError):
                continue
            text_value = text_part.strip()
            rows.append([ent_type, text_value, start, end])
    rows.sort(key=lambda r: (str(r[0]), r[2], r[3]))
    return rows


def run_extraction(
    doc_text,
    gold_entities,
    gold_relations=None,
    top_k=3,
    max_candidates=50,
    scoring="set_level",
    history=None,
    timing=None,
    steps_cfg_override=None,
):
    try:
        return _run_extraction_impl(
            doc_text,
            gold_entities,
            gold_relations=gold_relations,
            top_k=top_k,
            max_candidates=max_candidates,
            scoring=scoring,
            history=history,
            timing=timing,
            steps_cfg_override=steps_cfg_override,
        )
    except Exception as exc:
        _log_ui_error(exc)
        raise


def _run_extraction_impl(
    doc_text,
    gold_entities,
    gold_relations=None,
    top_k=3,
    max_candidates=50,
    scoring="set_level",
    history=None,
    timing=None,
    steps_cfg_override=None,
):
    if gold_relations is None:
        gold_relations = []
    if history is None:
        history = []
    if timing is not None:
        timing.clear()
        timing.update(
            {
                "retrieval_ms": 0.0,
                "candidates_ms": 0.0,
                "entity_extraction_ms": 0.0,
                "relation_extraction_ms": 0.0,
                "scoring_ms": 0.0,
            }
        )
    if steps_cfg_override is not None:
        steps_cfg = steps_cfg_override if isinstance(steps_cfg_override, dict) else {}
    else:
        steps_path = Path("config/steps.yaml")
        fallback_steps = Path("steps.yaml")
        if steps_path.exists():
            steps_cfg = load_yaml(str(steps_path))
        elif fallback_steps.exists():
            steps_cfg = load_yaml(str(fallback_steps))
        else:
            steps_cfg = {}
    pipeline_cfg = (
        steps_cfg.get("pipeline", {}) if isinstance(steps_cfg, dict) else {}
    )
    evaluation_cfg = (
        pipeline_cfg.get("evaluation", {}) if isinstance(pipeline_cfg, dict) else {}
    )
    eval_enabled = get_cfg(steps_cfg, "pipeline.evaluation.enabled", True)
    relation_eval_enabled = get_cfg(
        steps_cfg, "pipeline.evaluation.relations.enabled", True
    )
    scoring = scoring or "set_level"
    retrieval_cfg = pipeline_cfg.get("retrieval", {}) if isinstance(pipeline_cfg, dict) else {}
    candidates_cfg = pipeline_cfg.get("candidates", {}) if isinstance(pipeline_cfg, dict) else {}
    extraction_cfg = pipeline_cfg.get("extraction", {}) if isinstance(pipeline_cfg, dict) else {}
    trace_cfg = pipeline_cfg.get("trace", {}) if isinstance(pipeline_cfg, dict) else {}
    max_evidence_len = get_cfg(steps_cfg, "pipeline.relations.max_evidence_len", 240)
    relations_cfg = {
        "enabled": get_cfg(steps_cfg, "pipeline.relations.enabled", True),
        "type": get_cfg(steps_cfg, "pipeline.relations.type", "CID"),
        "max_relations": get_cfg(steps_cfg, "pipeline.relations.max_relations", 50),
        "evidence_window": get_cfg(steps_cfg, "pipeline.relations.evidence_window", 120),
        "max_evidence_len": max_evidence_len,
        "max_sentence_gap": get_cfg(steps_cfg, "pipeline.relations.max_sentence_gap", 0),
        "max_char_distance": get_cfg(steps_cfg, "pipeline.relations.max_char_distance", 400),
        "deny_enumeration_sent": get_cfg(
            steps_cfg, "pipeline.relations.deny_enumeration_sent", True
        ),
        "evidence_strategy": get_cfg(
            steps_cfg, "pipeline.relations.evidence_strategy", "min_window"
        ),
        "evidence_rag": {
            "enabled": get_cfg(steps_cfg, "pipeline.relations.evidence_rag.enabled", False),
            "mode": get_cfg(steps_cfg, "pipeline.relations.evidence_rag.mode", "sentence"),
            "top_n": get_cfg(steps_cfg, "pipeline.relations.evidence_rag.top_n", 3),
            "window_size": get_cfg(
                steps_cfg, "pipeline.relations.evidence_rag.window_size", 240
            ),
            "stride": get_cfg(steps_cfg, "pipeline.relations.evidence_rag.stride", 120),
            "max_evidence_len": get_cfg(
                steps_cfg,
                "pipeline.relations.evidence_rag.max_evidence_len",
                max_evidence_len,
            ),
        },
    }
    retrieval_enabled = (
        retrieval_cfg.get("enabled", True) if isinstance(retrieval_cfg, dict) else True
    )
    candidates_enabled = (
        candidates_cfg.get("enabled", True) if isinstance(candidates_cfg, dict) else True
    )
    extraction_enabled = (
        extraction_cfg.get("enabled", True) if isinstance(extraction_cfg, dict) else True
    )
    mode = (
        extraction_cfg.get("mode", "rag_dict")
        if isinstance(extraction_cfg, dict)
        else "rag_dict"
    )
    trace_enabled = (
        trace_cfg.get("enabled", True) if isinstance(trace_cfg, dict) else True
    )
    evidence_window = int(
        trace_cfg.get("evidence_window", 40) if isinstance(trace_cfg, dict) else 40
    )
    max_sources = int(
        trace_cfg.get("max_sources", 3) if isinstance(trace_cfg, dict) else 3
    )
    max_entities = int(
        trace_cfg.get("max_entities", 20) if isinstance(trace_cfg, dict) else 20
    )
    candidates_strategy = get_cfg(steps_cfg, "pipeline.candidates.strategy", "union_global")
    if not isinstance(candidates_strategy, str):
        candidates_strategy = "union_global"
    if candidates_strategy not in ("retrieval_only", "union_global"):
        candidates_strategy = "union_global"
    global_min_freq = get_cfg(steps_cfg, "pipeline.candidates.global_min_freq", 2)
    try:
        global_min_freq = int(global_min_freq)
    except (TypeError, ValueError):
        global_min_freq = 2
    if global_min_freq < 1:
        global_min_freq = 1
    relations_enabled = bool(relations_cfg.get("enabled", True))
    max_relations = relations_cfg.get("max_relations")
    if not isinstance(max_relations, int) or max_relations <= 0:
        max_relations = None
    if candidates_strategy == "union_global":
        extractor = load_extractor_full()
    else:
        extractor = load_extractor()
    top_k = int(top_k)
    max_candidates = int(max_candidates) if max_candidates is not None else None
    if max_candidates is not None and max_candidates <= 0:
        max_candidates = None
    steps_top_k = None
    steps_max_d = None
    steps_max_c = None
    steps_max_all = None
    value = get_cfg(steps_cfg, "pipeline.retrieval.top_k")
    if isinstance(value, int) and value > 0:
        steps_top_k = value
    value = get_cfg(steps_cfg, "pipeline.candidates.max_candidates_disease")
    if isinstance(value, int) and value > 0:
        steps_max_d = value
    value = get_cfg(steps_cfg, "pipeline.candidates.max_candidates_chemical")
    if isinstance(value, int) and value > 0:
        steps_max_c = value
    value = get_cfg(steps_cfg, "pipeline.candidates.max_candidates")
    if isinstance(value, int) and value > 0:
        steps_max_all = value
    effective_top_k = steps_top_k if steps_top_k is not None else top_k
    if max_candidates is not None and max_candidates > 0:
        effective_max_candidates = max_candidates
    elif steps_max_d is not None or steps_max_c is not None:
        # Use the larger limit to avoid truncating either type in a single UI list.
        effective_max_candidates = max(
            value for value in (steps_max_d, steps_max_c) if value is not None
        )
    elif steps_max_all is not None:
        effective_max_candidates = steps_max_all
    else:
        effective_max_candidates = max_candidates
    extractor.top_k = effective_top_k
    gold_list = gold_entities if isinstance(gold_entities, list) else []
    gold_relations = gold_relations if isinstance(gold_relations, list) else []

    empty_candidates = {"Disease": [], "Chemical": [], "Unknown": []}
    candidates_stats = {
        "strategy": candidates_strategy,
        "retrieval_count_disease": 0,
        "retrieval_count_chemical": 0,
        "global_count_disease": 0,
        "global_count_chemical": 0,
        "union_count_disease": 0,
        "union_count_chemical": 0,
        "contains_clarithromycin": False,
        "global_source": getattr(extractor, "global_source", "train"),
    }
    if mode == "ner_model":
        t0 = time.perf_counter()
        result = extractor.evaluate_sample_typed(
            doc_text,
            top_k=effective_top_k,
            max_candidates=effective_max_candidates,
            steps_cfg=steps_cfg,
        )
        if timing is not None:
            timing["entity_extraction_ms"] = (time.perf_counter() - t0) * 1000.0
        hits = result.get("hits", [])
        candidates = result.get("candidates", {}) or {}
        preds = result.get("predicted", []) or []
        if not extraction_enabled:
            preds = []
    else:
        t_candidates = None
        retrieval_candidates = empty_candidates
        global_candidates = empty_candidates

        def _merge_candidates(primary, secondary):
            merged = {"Disease": [], "Chemical": [], "Unknown": []}
            for ent_type in ("Disease", "Chemical", "Unknown"):
                seen = set()
                for source in (primary, secondary):
                    for value in source.get(ent_type, []) or []:
                        norm = _normalize_text(value)
                        if not norm or norm in seen:
                            continue
                        seen.add(norm)
                        merged[ent_type].append(value)
            return merged

        if mode == "dict_only":
            hits = []
            if candidates_enabled:
                t_candidates = time.perf_counter()
                global_candidates = extractor.build_global_lexicon(
                    min_freq=global_min_freq
                )
            else:
                global_candidates = empty_candidates
            candidates = global_candidates
        else:
            if retrieval_enabled:
                t0 = time.perf_counter()
                hits = extractor.retrieve(doc_text, top_k=effective_top_k)
                if timing is not None:
                    timing["retrieval_ms"] = (time.perf_counter() - t0) * 1000.0
            else:
                hits = []
            if candidates_enabled and hits:
                t_candidates = time.perf_counter()
                retrieval_candidates = extractor.build_candidate_lexicon(hits)
            else:
                retrieval_candidates = empty_candidates
            if candidates_enabled and candidates_strategy == "union_global":
                global_candidates = extractor.build_global_lexicon(
                    min_freq=global_min_freq
                )
            else:
                global_candidates = empty_candidates
            if candidates_strategy == "union_global":
                candidates = _merge_candidates(retrieval_candidates, global_candidates)
            else:
                candidates = retrieval_candidates

        candidates_stats["retrieval_count_disease"] = len(
            retrieval_candidates.get("Disease", [])
        )
        candidates_stats["retrieval_count_chemical"] = len(
            retrieval_candidates.get("Chemical", [])
        )
        candidates_stats["global_count_disease"] = len(global_candidates.get("Disease", []))
        candidates_stats["global_count_chemical"] = len(global_candidates.get("Chemical", []))
        candidates_stats["union_count_disease"] = len(candidates.get("Disease", []))
        candidates_stats["union_count_chemical"] = len(candidates.get("Chemical", []))
        if effective_max_candidates is not None:
            truncated = {}
            for key, values in candidates.items():
                normalized_values = (
                    list(values) if isinstance(values, (list, tuple)) else list(values)
                )
                if key in ("Disease", "Chemical"):
                    normalized_values = _prioritize_doc_hits(
                        doc_text, normalized_values, max_n=effective_max_candidates
                    )
                else:
                    normalized_values = normalized_values[:effective_max_candidates]
                truncated[key] = normalized_values
            candidates = truncated
        candidates_stats["contains_clarithromycin"] = any(
            _normalize_text(value) == "clarithromycin"
            for value in candidates.get("Chemical", [])
        )
        if candidates_enabled and timing is not None and t_candidates is not None:
            timing["candidates_ms"] = (time.perf_counter() - t_candidates) * 1000.0

        if extraction_enabled and any(candidates.get(key) for key in candidates):
            t0 = time.perf_counter()
            preds = extractor.extract_typed(doc_text, candidates)
            if timing is not None:
                timing["entity_extraction_ms"] = (time.perf_counter() - t0) * 1000.0
        else:
            preds = []
    if relations_enabled:
        t0 = time.perf_counter()
        pred_relations = infer_cid_relations(doc_text, preds, cfg=relations_cfg)
        if timing is not None:
            timing["relation_extraction_ms"] = (time.perf_counter() - t0) * 1000.0
        if max_relations is not None:
            pred_relations = pred_relations[:max_relations]
    else:
        pred_relations = []
    if relation_eval_enabled:
        relation_scores = score_relations(
            pred_relations,
            gold_relations,
            preds,
            gold_list,
            mode="text",
        )
        relation_metrics = relation_scores
        relation_fp = relation_scores.get("false_positives", [])
        relation_fn = relation_scores.get("false_negatives", [])
    else:
        relation_metrics = None
        relation_fp = None
        relation_fn = None
    gold_grouped = _group_entities_by_type(gold_list)
    pred_grouped = _group_entities_by_type(preds)
    has_gold = any(
        ent.get("type") in ("Disease", "Chemical") and _normalize_text(ent.get("text", ""))
        for ent in _ensure_entities(gold_list)
    )
    if not eval_enabled or not has_gold:
        metrics = None
    else:
        t0 = time.perf_counter()
        metrics = score_entities_by_type(preds, gold_list, scoring_mode=scoring)
        if timing is not None:
            timing["scoring_ms"] = (time.perf_counter() - t0) * 1000.0
        highlighted = highlight_text(doc_text, preds)
        highlighted_view = build_highlight_payload(doc_text, preds)

    def _m(metrics, name):
        mapping = {"overall": "Overall", "disease": "Disease", "chemical": "Chemical"}
        for k in (name, name.lower(), name.capitalize(), name.upper(), mapping.get(name, "")):
            if k and k in metrics:
                return metrics[k]
        raise KeyError(name)

    if metrics:
        m_overall = _m(metrics, "overall")
        m_disease = _m(metrics, "disease")
        m_chemical = _m(metrics, "chemical")

    response_lines = [
        f"Predicted Disease: {', '.join(pred_grouped['Disease']) or '(none)'}",
        f"Predicted Chemical: {', '.join(pred_grouped['Chemical']) or '(none)'}",
    ]
    if not eval_enabled:
        response_lines.append("Evaluation disabled by steps.yaml.")
    elif metrics:
        response_lines.append(
            "Overall P={precision:.3f} R={recall:.3f} F1={f1:.3f}".format(**m_overall)
        )
    else:
        response_lines.append("No gold labels; skip scoring.")

    history = list(history) if history else []
    history.append({"role": "user", "content": doc_text})
    history.append({"role": "assistant", "content": "\n".join(response_lines)})

    trace_text = (
        "Enabled steps: "
        f"retrieval={retrieval_enabled}, "
        f"candidates={candidates_enabled}, "
        f"extraction={extraction_enabled}, "
        f"evaluation={eval_enabled}\n"
        "Effective params (from steps.yaml): "
        f"top_k={effective_top_k}, max_candidates={effective_max_candidates}\n"
        f"Extraction mode: {mode}\n"
        "Retrieval hits:\n"
        + (format_hits(hits) or "(no hits)")
    )
    if trace_enabled:
        provenance = {}
        if mode == "rag_dict":
            for hit in hits:
                for ent in normalize_entities(hit.entities):
                    ent_type = ent.get("type", "Unknown")
                    if ent_type not in ("Disease", "Chemical"):
                        continue
                    ent_text = ent.get("text", "")
                    norm = _normalize_text(ent_text)
                    if not norm:
                        continue
                    key = (ent_type, norm)
                    provenance.setdefault(key, [])
                    provenance[key].append({"doc_id": hit.doc_id, "score": hit.score})

        evidence_lines = [
            f"Match evidence (window={evidence_window}, max_sources={max_sources}):"
        ]
        if not preds:
            evidence_lines.append("- (no predicted entities)")
        else:
            for ent in preds[:max_entities]:
                ent_type = ent.get("type", "Unknown")
                start = ent.get("start", -1)
                end = ent.get("end", -1)
                match_text = ent.get("text", "")
                evidence_lines.append(
                    f"- {ent_type} span={start}:{end} text={match_text}"
                )
                if start >= 0 and end >= 0:
                    left = doc_text[max(0, start - evidence_window) : start]
                    right = doc_text[end : end + evidence_window]
                    evidence_lines.append(f"  {left}[[{match_text}]]{right}")
                if mode == "dict_only":
                    evidence_lines.append("  sources: global_dict")
                else:
                    norm = _normalize_text(match_text)
                    sources = []
                    for item in provenance.get((ent_type, norm), [])[:max_sources]:
                        sources.append(
                            f"doc_id={item['doc_id']} score={item['score']:.4f}"
                        )
                    if sources:
                        evidence_lines.append("  sources: " + "; ".join(sources))
                    else:
                        evidence_lines.append("  sources: (none)")
        trace_text += "\n\n" + "\n".join(evidence_lines)
    evidence_rows = build_evidence(doc_text, candidates, preds)
    evidence_block = ["Evidence:"]
    if not evidence_rows:
        evidence_block.append("(none)")
    else:
        for item in evidence_rows:
            ent_type = item.get("type", "Unknown")
            start = item.get("start", -1)
            end = item.get("end", -1)
            match_text = item.get("text", "")
            candidate = item.get("matched_candidate", "")
            evidence_block.append(
                f'- {ent_type}  [{start},{end}] "{match_text}"  <- candidate="{candidate}"'
            )
    trace_text += "\n\n" + "\n".join(evidence_block)
    candidates_text = _format_candidates_by_type(
        candidates, max_items=effective_max_candidates
    )
    candidates_text = (
        f"Candidates strategy: {candidates_strategy}, "
        f"union sizes: Disease={candidates_stats['union_count_disease']} "
        f"Chemical={candidates_stats['union_count_chemical']}\n"
        + candidates_text
    )

    def _m(metrics_map, name):
        mapping = {"overall": "Overall", "disease": "Disease", "chemical": "Chemical"}
        for key in (
            name,
            name.lower(),
            name.capitalize(),
            name.upper(),
            mapping.get(name, ""),
        ):
            if key and key in metrics_map:
                return metrics_map[key]
        raise KeyError(name)

    if not eval_enabled:
        metrics_text = f"Scoring: {scoring}\nEvaluation disabled by steps.yaml."
    elif metrics:
        m_overall = _m(metrics, "overall")
        m_disease = _m(metrics, "disease")
        m_chemical = _m(metrics, "chemical")
        metrics_text = "\n".join(
            [
                f"Scoring: {scoring}",
                "Overall Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}".format(
                    **m_overall
                ),
                "Disease  Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}".format(
                    **m_disease
                ),
                "Chemical Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}".format(
                    **m_chemical
                ),
            ]
        )
    else:
        metrics_text = f"Scoring: {scoring}\nNo gold labels; skip scoring."

    return (
        history,
        trace_text,
        metrics_text,
        gold_grouped,
        pred_grouped,
        candidates_text,
        history,
        highlighted,
        pred_relations,
        relation_metrics,
        relation_fp,
        relation_fn,
        preds,
        candidates_stats,
        candidates,
    )


def run_extraction_result(
    doc_text,
    gold_entities,
    gold_relations=None,
    top_k=3,
    max_candidates=50,
    scoring="set_level",
    min_rel_conf=0.0,
    steps_cfg_override=None,
    history=None,
):
    doc_id = None
    text_value = doc_text if isinstance(doc_text, str) else ""
    if gold_relations is None:
        gold_relations = []
    try:
        if isinstance(doc_text, dict):
            doc_id = (
                doc_text.get("doc_id")
                or doc_text.get("id")
                or doc_text.get("document_id")
            )
            text_value = doc_text.get("text", "")
        if doc_id is None and isinstance(gold_entities, dict):
            doc_id = (
                gold_entities.get("doc_id")
                or gold_entities.get("id")
                or gold_entities.get("document_id")
            )
        if doc_id is None and isinstance(gold_relations, dict):
            doc_id = (
                gold_relations.get("doc_id")
                or gold_relations.get("id")
                or gold_relations.get("document_id")
            )

        if steps_cfg_override is not None:
            steps_cfg = steps_cfg_override if isinstance(steps_cfg_override, dict) else {}
        else:
            steps_path = Path("config/steps.yaml")
            fallback_steps = Path("steps.yaml")
            if steps_path.exists():
                steps_cfg = load_yaml(str(steps_path))
            elif fallback_steps.exists():
                steps_cfg = load_yaml(str(fallback_steps))
            else:
                steps_cfg = {}

        timing_ms = {}
        outputs = run_extraction(
            text_value,
            gold_entities,
            gold_relations=gold_relations,
            top_k=top_k,
            max_candidates=max_candidates,
            scoring=scoring,
            history=history,
            timing=timing_ms,
            steps_cfg_override=steps_cfg,
        )

        def _get(index, default):
            return outputs[index] if len(outputs) > index else default

        trace_value = _get(1, "")
        if isinstance(trace_value, dict):
            trace_struct = trace_value
            trace_text = ""
        else:
            trace_text = str(trace_value) if trace_value is not None else ""
            trace_struct = {}

        relation_metrics_value = _get(9, {}) or {}
        if isinstance(relation_metrics_value, dict):
            relation_metrics_text = relation_metrics_value
            relation_metrics_mesh = relation_metrics_value.get("mesh_metrics")
            if not isinstance(relation_metrics_mesh, dict) or not relation_metrics_mesh:
                relation_metrics_mesh = {
                    "skipped": True,
                    "reason": "no mesh ids available",
                }
        else:
            relation_metrics_text = {}
            relation_metrics_mesh = {"skipped": True, "reason": "no mesh ids available"}

        evidence_rag_info = {
            "enabled": False,
            "mode": "sentence",
            "top_n": 3,
            "num_passages": 0,
            "selected_evidence_preview": [],
        }
        relation_eval_enabled = bool(
            get_cfg(steps_cfg, "pipeline.evaluation.relations.enabled", True)
        )
        eval_enabled = bool(get_cfg(steps_cfg, "pipeline.evaluation.enabled", True))
        try:
            enabled = bool(get_cfg(steps_cfg, "pipeline.relations.evidence_rag.enabled", False))
            mode = get_cfg(steps_cfg, "pipeline.relations.evidence_rag.mode", "sentence")
            top_n = get_cfg(steps_cfg, "pipeline.relations.evidence_rag.top_n", 3)
            window_size = get_cfg(
                steps_cfg, "pipeline.relations.evidence_rag.window_size", 240
            )
            stride = get_cfg(steps_cfg, "pipeline.relations.evidence_rag.stride", 120)
            evidence_rag_info.update(
                {
                    "enabled": enabled,
                    "mode": mode,
                    "top_n": int(top_n) if isinstance(top_n, int) or str(top_n).isdigit() else 3,
                }
            )
            if enabled and text_value:
                passages = split_passages(
                    text_value,
                    mode=mode,
                    window_size=int(window_size) if isinstance(window_size, int) or str(window_size).isdigit() else 240,
                    stride=int(stride) if isinstance(stride, int) or str(stride).isdigit() else 120,
                )
                evidence_rag_info["num_passages"] = len(passages)
                preview = []
                rels = _get(8, []) or []
                for rel in rels[:3]:
                    if not isinstance(rel, dict):
                        continue
                    span = rel.get("evidence_span", {})
                    start = span.get("start") if isinstance(span, dict) else None
                    end = span.get("end") if isinstance(span, dict) else None
                    score = span.get("score") if isinstance(span, dict) else None
                    pid = None
                    snippet = ""
                    if isinstance(start, int) and isinstance(end, int):
                        for p in passages:
                            if p.get("start") == start and p.get("end") == end:
                                pid = p.get("pid")
                                snippet = p.get("text", "")[:120]
                                break
                    if not snippet:
                        snippet = str(rel.get("evidence", ""))[:120]
                    preview.append(
                        {
                            "pid": pid,
                            "start": start,
                            "end": end,
                            "score": score,
                            "text_snippet": snippet,
                        }
                    )
                evidence_rag_info["selected_evidence_preview"] = preview
        except Exception:
            evidence_rag_info = {
                "enabled": False,
                "mode": "sentence",
                "top_n": 3,
                "num_passages": 0,
                "selected_evidence_preview": [],
            }

        pred_entities_raw = _get(12, []) if isinstance(_get(12, []), list) else []
        pred_entities_by_type = _get(4, {"Disease": [], "Chemical": []})
        mesh_linking = {
            "enabled": False,
            "linked": 0,
            "total": len(pred_entities_raw) if isinstance(pred_entities_raw, list) else 0,
            "source": "lexicon_exact",
            "min_freq": 2,
        }
        if isinstance(pred_entities_raw, list):
            try:
                lexicon = load_mesh_lexicon(min_freq=2)
                link_entities_to_mesh(pred_entities_raw, lexicon)
                mesh_linking["enabled"] = True
                linked = 0
                for ent in pred_entities_raw:
                    if isinstance(ent, dict) and ent.get("mesh_id"):
                        linked += 1
                mesh_linking["linked"] = linked
            except Exception as exc:
                mesh_linking["enabled"] = False
                mesh_linking["skipped"] = True
                mesh_linking["reason"] = str(exc)
        else:
            mesh_linking["skipped"] = True
            mesh_linking["reason"] = "pred_entities missing"

        pred_relations_value = _get(8, []) or []
        pred_relations_filtered = filter_relations(pred_relations_value, min_rel_conf)
        candidates_stats_value = _get(13, {}) if isinstance(_get(13, {}), dict) else {}
        candidates_value = _get(14, {}) if isinstance(_get(14, {}), dict) else {}
        try:
            top_n = int(max_candidates)
        except (TypeError, ValueError):
            top_n = 50
        if top_n <= 0:
            top_n = 50
        disease_rows = candidates_to_rows(candidates_value.get("Disease", []), top_n)
        chemical_rows = candidates_to_rows(candidates_value.get("Chemical", []), top_n)
        trace_struct["evidence_rag"] = evidence_rag_info
        trace_struct["mesh_linking"] = mesh_linking
        trace_struct["candidates_stats"] = candidates_stats_value
        trace_struct["effective_steps"] = (
            steps_cfg.get("pipeline", steps_cfg) if isinstance(steps_cfg, dict) else {}
        )
        if relation_eval_enabled:
            try:
                relation_scores_post = score_relations(
                    pred_relations_filtered,
                    gold_relations if isinstance(gold_relations, list) else [],
                    pred_entities_raw,
                    gold_entities if isinstance(gold_entities, list) else [],
                    mode="text",
                )
            except Exception as exc:
                relation_scores_post = {}
                relation_scores_post["mesh_metrics"] = {
                    "skipped": True,
                    "reason": str(exc),
                }
        else:
            relation_scores_post = {}
            relation_scores_post["mesh_metrics"] = {
                "skipped": True,
                "reason": "disabled",
            }
        return {
            "doc_id": doc_id,
            "text": text_value,
            "chat_history": _get(0, []),
            "trace": trace_struct,
            "trace_text": trace_text,
            "entity_metrics": _get(2, ""),
            "gold_entities_by_type": _get(3, {"Disease": [], "Chemical": []}),
            "pred_entities": pred_entities_raw,
            "pred_entities_by_type": pred_entities_by_type,
            "candidates_text": _get(5, ""),
            "history": _get(6, []),
            "highlighted_text": _get(7, ""),
            "highlighted_view": build_highlight_payload(text_value, pred_entities_raw),
            "pred_relations": pred_relations_filtered,
            "relation_metrics": relation_scores_post,
            "relation_metrics_text": relation_scores_post,
            "relation_metrics_mesh": relation_scores_post.get(
                "mesh_metrics",
                {"skipped": True, "reason": "no mesh ids available"},
            ),
            "relation_fp": relation_scores_post.get("false_positives", []),
            "relation_fn": relation_scores_post.get("false_negatives", []),
            "mesh_linking_summary": trace_struct.get("mesh_linking", {}),
            "evidence": "",
            "hits": [],
            "timing_ms": timing_ms or {},
            "disease_candidates_rows": disease_rows,
            "chemical_candidates_rows": chemical_rows,
            "error": "",
        }
    except Exception as exc:
        _log_ui_error(exc)
        return {
            "doc_id": doc_id,
            "text": text_value,
            "chat_history": [],
            "trace": {"evidence_rag": {"enabled": False}},
            "trace_text": "",
            "entity_metrics": "",
            "gold_entities_by_type": {"Disease": [], "Chemical": []},
            "pred_entities": [],
            "pred_entities_by_type": {"Disease": [], "Chemical": []},
            "candidates_text": "",
            "history": history or [],
            "highlighted_text": "",
            "highlighted_view": {"text": "", "entities": []},
            "pred_relations": [],
            "relation_metrics": {},
            "relation_metrics_text": {},
            "relation_metrics_mesh": {"skipped": True, "reason": "no mesh ids available"},
            "relation_fp": [],
            "relation_fn": [],
            "mesh_linking_summary": {},
            "evidence": "",
            "hits": [],
            "timing_ms": {},
            "disease_candidates_rows": [],
            "chemical_candidates_rows": [],
            "error": f"Error: {exc}",
        }


def run_batch_eval(max_test=5, sample_strategy="first_n", random_seed=42, scoring="set_level"):
    try:
        return _run_batch_eval_impl(
            max_test=max_test,
            sample_strategy=sample_strategy,
            random_seed=random_seed,
            scoring=scoring,
        )
    except Exception as exc:
        _log_ui_error(exc)
        return {
            "summary_text": "",
            "report_files": [],
            "results": [],
            "results_jsonl_path": "",
            "error_cases_path": "",
            "overall_relation_metrics_text": {},
            "overall_relation_metrics_mesh": {"skipped": True, "reason": "error"},
            "metadata": {},
            "error": f"Error: {exc}",
        }


def _run_batch_eval_impl(
    max_test=5, sample_strategy="first_n", random_seed=42, scoring="set_level"
):
    steps_path = Path("config/steps.yaml")
    fallback_steps = Path("steps.yaml")
    if steps_path.exists():
        steps_cfg = load_yaml(str(steps_path))
    elif fallback_steps.exists():
        steps_cfg = load_yaml(str(fallback_steps))
    else:
        steps_cfg = {}
    pipeline_cfg = (
        steps_cfg.get("pipeline", {}) if isinstance(steps_cfg, dict) else {}
    )
    evaluation_cfg = (
        pipeline_cfg.get("evaluation", {}) if isinstance(pipeline_cfg, dict) else {}
    )
    eval_enabled = get_cfg(steps_cfg, "pipeline.evaluation.enabled", True)
    scoring_mode = get_cfg(steps_cfg, "pipeline.evaluation.scoring_mode", "set_level")
    retrieval_cfg = pipeline_cfg.get("retrieval", {}) if isinstance(pipeline_cfg, dict) else {}
    candidates_cfg = pipeline_cfg.get("candidates", {}) if isinstance(pipeline_cfg, dict) else {}
    extraction_cfg = pipeline_cfg.get("extraction", {}) if isinstance(pipeline_cfg, dict) else {}
    trace_cfg = pipeline_cfg.get("trace", {}) if isinstance(pipeline_cfg, dict) else {}
    retrieval_enabled = (
        retrieval_cfg.get("enabled", True) if isinstance(retrieval_cfg, dict) else True
    )
    candidates_enabled = (
        candidates_cfg.get("enabled", True) if isinstance(candidates_cfg, dict) else True
    )
    extraction_enabled = (
        extraction_cfg.get("enabled", True) if isinstance(extraction_cfg, dict) else True
    )
    mode = (
        extraction_cfg.get("mode", "rag_dict")
        if isinstance(extraction_cfg, dict)
        else "rag_dict"
    )
    trace_enabled = (
        trace_cfg.get("enabled", True) if isinstance(trace_cfg, dict) else True
    )
    evidence_window = int(
        trace_cfg.get("evidence_window", 40) if isinstance(trace_cfg, dict) else 40
    )
    max_sources = int(
        trace_cfg.get("max_sources", 3) if isinstance(trace_cfg, dict) else 3
    )
    max_entities = int(
        trace_cfg.get("max_entities", 20) if isinstance(trace_cfg, dict) else 20
    )
    candidates_strategy = get_cfg(steps_cfg, "pipeline.candidates.strategy", "union_global")
    if not isinstance(candidates_strategy, str):
        candidates_strategy = "union_global"
    if candidates_strategy not in ("retrieval_only", "union_global"):
        candidates_strategy = "union_global"
    global_min_freq = get_cfg(steps_cfg, "pipeline.candidates.global_min_freq", 2)
    try:
        global_min_freq = int(global_min_freq)
    except (TypeError, ValueError):
        global_min_freq = 2
    if global_min_freq < 1:
        global_min_freq = 1

    if candidates_strategy == "union_global":
        extractor = load_extractor_full()
    else:
        extractor = load_extractor()
    steps_top_k = None
    steps_max_d = None
    steps_max_c = None
    steps_max_all = None
    value = get_cfg(steps_cfg, "pipeline.retrieval.top_k")
    if isinstance(value, int) and value > 0:
        steps_top_k = value
    value = get_cfg(steps_cfg, "pipeline.candidates.max_candidates_disease")
    if isinstance(value, int) and value > 0:
        steps_max_d = value
    value = get_cfg(steps_cfg, "pipeline.candidates.max_candidates_chemical")
    if isinstance(value, int) and value > 0:
        steps_max_c = value
    value = get_cfg(steps_cfg, "pipeline.candidates.max_candidates")
    if isinstance(value, int) and value > 0:
        steps_max_all = value
    effective_top_k = steps_top_k if steps_top_k is not None else extractor.top_k
    if steps_max_d is not None or steps_max_c is not None:
        effective_max_candidates = max(
            value for value in (steps_max_d, steps_max_c) if value is not None
        )
    elif steps_max_all is not None:
        effective_max_candidates = steps_max_all
    else:
        effective_max_candidates = None
    extractor.top_k = effective_top_k

    docs = load_docs()
    test_docs = docs.get("test", [])
    max_test = int(max_test) if max_test is not None else len(test_docs)
    max_test = max(0, min(max_test, len(test_docs)))
    if sample_strategy != "first_n":
        sample_strategy = "first_n"
    sample_indices = list(range(max_test))

    def count_by_type(entities):
        counts = {"Disease": 0, "Chemical": 0}
        for ent in _ensure_entities(entities):
            ent_type = ent.get("type", "Unknown")
            if ent_type in counts:
                counts[ent_type] += 1
        return counts

    output_dir = Path("artifacts/reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "batch_eval.jsonl"

    def _m(metrics, name):
        key_map = {"overall": "Overall", "disease": "Disease", "chemical": "Chemical"}
        for key in (
            name,
            name.lower(),
            name.capitalize(),
            name.upper(),
            key_map.get(name, ""),
        ):
            if key and key in metrics:
                return metrics[key]
        raise KeyError(name)

    totals = {
        "Disease": {"tp": 0, "fp": 0, "fn": 0},
        "Chemical": {"tp": 0, "fp": 0, "fn": 0},
    }
    scored_count = 0
    skipped_count = 0
    results = []
    error_candidates = []

    csv_rows = []
    with output_path.open("w", encoding="utf-8") as handle:
        for sample_index in sample_indices:
            sample = test_docs[sample_index]
            text = sample.get("text", "")
            gold_entities = sample.get("entities") or []
            gold_relations = sample.get("relations") or []
            doc_input = {
                "id": sample.get("id") or sample.get("doc_id") or sample.get("document_id"),
                "text": text,
            }
            result = run_extraction_result(
                doc_input,
                gold_entities,
                gold_relations=gold_relations,
                top_k=effective_top_k,
                max_candidates=effective_max_candidates or 0,
                scoring=scoring,
                history=[],
            )
            if isinstance(result, dict):
                result.setdefault("relation_metrics_text", result.get("relation_metrics", {}) or {})
                mesh_metrics = {}
                relation_metrics = result.get("relation_metrics", {})
                if isinstance(relation_metrics, dict):
                    mesh_metrics = relation_metrics.get("mesh_metrics", {}) or {}
                result.setdefault(
                    "relation_metrics_mesh",
                    mesh_metrics or {"skipped": True, "reason": "no mesh ids available"},
                )
            results.append(result)
            if results:
                last_result = results[-1]
                error_candidates.append(
                    {
                        "doc_id": last_result.get("doc_id"),
                        "text_snippet": text[:300] if isinstance(text, str) else "",
                        "relation_metrics": last_result.get("relation_metrics") or {},
                        "gold_relations": gold_relations,
                        "pred_relations": last_result.get("pred_relations", []),
                    }
                )

            empty_candidates = {"Disease": [], "Chemical": [], "Unknown": []}

            def _merge_candidates(primary, secondary):
                merged = {"Disease": [], "Chemical": [], "Unknown": []}
                for ent_type in ("Disease", "Chemical", "Unknown"):
                    seen = set()
                    for source in (primary, secondary):
                        for value in source.get(ent_type, []) or []:
                            norm = _normalize_text(value)
                            if not norm or norm in seen:
                                continue
                            seen.add(norm)
                            merged[ent_type].append(value)
                return merged

            if mode == "dict_only":
                hits = []
                if candidates_enabled:
                    candidates = extractor.build_global_lexicon(
                        min_freq=global_min_freq
                    )
                else:
                    candidates = empty_candidates
            else:
                if retrieval_enabled:
                    hits = extractor.retrieve(text, top_k=effective_top_k)
                else:
                    hits = []
                if candidates_enabled and hits:
                    retrieval_candidates = extractor.build_candidate_lexicon(hits)
                else:
                    retrieval_candidates = empty_candidates
                if candidates_enabled and candidates_strategy == "union_global":
                    global_candidates = extractor.build_global_lexicon(
                        min_freq=global_min_freq
                    )
                else:
                    global_candidates = empty_candidates
                if candidates_strategy == "union_global":
                    candidates = _merge_candidates(retrieval_candidates, global_candidates)
                else:
                    candidates = retrieval_candidates
            if effective_max_candidates is not None:
                truncated = {}
                for key, values in candidates.items():
                    normalized_values = (
                        list(values) if isinstance(values, (list, tuple)) else list(values)
                    )
                    if key in ("Disease", "Chemical"):
                        normalized_values = _prioritize_doc_hits(
                            text, normalized_values, max_n=effective_max_candidates
                        )
                    else:
                        normalized_values = normalized_values[:effective_max_candidates]
                    truncated[key] = normalized_values
                candidates = truncated

            if extraction_enabled and any(candidates.get(key) for key in candidates):
                preds = extractor.extract_typed(text, candidates)
            else:
                preds = []

            gold_counts = count_by_type(gold_entities)
            pred_counts = count_by_type(preds)

            if not eval_enabled:
                metrics = None
            else:
                metrics = score_entities_by_type(
                    preds, gold_entities, scoring_mode=scoring
                )

            skipped = metrics is None
            tp_fp_fn = {}
            if metrics:
                for key in ("Disease", "Chemical", "overall"):
                    m = _m(metrics, key)
                    tp_fp_fn[key] = {
                        "tp": m["tp"],
                        "fp": m["fp"],
                        "fn": m["fn"],
                    }
                for key in ("Disease", "Chemical"):
                    m = _m(metrics, key)
                    totals[key]["tp"] += m["tp"]
                    totals[key]["fp"] += m["fp"]
                    totals[key]["fn"] += m["fn"]
                scored_count += 1
            else:
                skipped_count += 1

            evidence_preview = []
            if trace_enabled and preds:
                provenance = {}
                if mode == "rag_dict":
                    for hit in hits:
                        for ent in normalize_entities(hit.entities):
                            ent_type = ent.get("type", "Unknown")
                            if ent_type not in ("Disease", "Chemical"):
                                continue
                            ent_text = ent.get("text", "")
                            norm = _normalize_text(ent_text)
                            if not norm:
                                continue
                            key = (ent_type, norm)
                            provenance.setdefault(key, [])
                            provenance[key].append(
                                {"doc_id": hit.doc_id, "score": hit.score}
                            )
                preview_limit = min(3, max_entities)
                for ent in preds[:preview_limit]:
                    ent_type = ent.get("type", "Unknown")
                    start = ent.get("start", -1)
                    end = ent.get("end", -1)
                    match_text = ent.get("text", "")
                    if start >= 0 and end >= 0:
                        left = text[max(0, start - evidence_window) : start]
                        right = text[end : end + evidence_window]
                        snippet = f"{left}[[{match_text}]]{right}"
                    else:
                        snippet = f"[[{match_text}]]"
                    if mode == "dict_only":
                        sources = "global_dict"
                    else:
                        norm = _normalize_text(match_text)
                        source_items = []
                        for item in provenance.get((ent_type, norm), [])[:max_sources]:
                            source_items.append(
                                f"doc_id={item['doc_id']},score={item['score']:.4f}"
                            )
                        sources = "; ".join(source_items) if source_items else "(none)"
                    evidence_preview.append(
                        f"{ent_type} span={start}:{end} {snippet} sources: {sources}"
                    )

            record = {
                "sample_index": sample_index,
                "mode": mode,
                "scoring": scoring,
                "scoring_mode": scoring_mode,
                "enabled_steps": {
                    "retrieval": retrieval_enabled,
                    "candidates": candidates_enabled,
                    "extraction": extraction_enabled,
                    "evaluation": eval_enabled,
                },
                "gold_counts": gold_counts,
                "pred_counts": pred_counts,
                "tp_fp_fn": tp_fp_fn,
                "evidence_preview": evidence_preview,
                "skipped": skipped,
            }
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
            row = {
                "mode": mode,
                "scoring": scoring,
                "sample_index": sample_index,
                "scoring_mode": scoring_mode,
                "skipped": skipped,
                "gold_disease": gold_counts.get("Disease", 0),
                "gold_chemical": gold_counts.get("Chemical", 0),
                "pred_disease": pred_counts.get("Disease", 0),
                "pred_chemical": pred_counts.get("Chemical", 0),
                "tp_disease": tp_fp_fn.get("Disease", {}).get("tp", 0),
                "fp_disease": tp_fp_fn.get("Disease", {}).get("fp", 0),
                "fn_disease": tp_fp_fn.get("Disease", {}).get("fn", 0),
                "tp_chemical": tp_fp_fn.get("Chemical", {}).get("tp", 0),
                "fp_chemical": tp_fp_fn.get("Chemical", {}).get("fp", 0),
                "fn_chemical": tp_fp_fn.get("Chemical", {}).get("fn", 0),
                "tp_overall": tp_fp_fn.get("overall", {}).get("tp", 0),
                "fp_overall": tp_fp_fn.get("overall", {}).get("fp", 0),
                "fn_overall": tp_fp_fn.get("overall", {}).get("fn", 0),
            }
            csv_rows.append(row)

    csv_path = output_dir / "batch_eval.csv"
    fieldnames = [
        "mode",
        "scoring",
        "sample_index",
        "scoring_mode",
        "skipped",
        "gold_disease",
        "gold_chemical",
        "pred_disease",
        "pred_chemical",
        "tp_disease",
        "fp_disease",
        "fn_disease",
        "tp_chemical",
        "fp_chemical",
        "fn_chemical",
        "tp_overall",
        "fp_overall",
        "fn_overall",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    def prf(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return precision, recall, f1

    overall_tp = totals["Disease"]["tp"] + totals["Chemical"]["tp"]
    overall_fp = totals["Disease"]["fp"] + totals["Chemical"]["fp"]
    overall_fn = totals["Disease"]["fn"] + totals["Chemical"]["fn"]
    overall_p, overall_r, overall_f1 = prf(overall_tp, overall_fp, overall_fn)
    disease_p, disease_r, disease_f1 = prf(
        totals["Disease"]["tp"], totals["Disease"]["fp"], totals["Disease"]["fn"]
    )
    chemical_p, chemical_r, chemical_f1 = prf(
        totals["Chemical"]["tp"], totals["Chemical"]["fp"], totals["Chemical"]["fn"]
    )

    summary_text = "\n".join(
        [
            f"Overall TP={overall_tp} FP={overall_fp} FN={overall_fn} P={overall_p:.3f} R={overall_r:.3f} F1={overall_f1:.3f}",
            f"Disease TP={totals['Disease']['tp']} FP={totals['Disease']['fp']} FN={totals['Disease']['fn']} P={disease_p:.3f} R={disease_r:.3f} F1={disease_f1:.3f}",
            f"Chemical TP={totals['Chemical']['tp']} FP={totals['Chemical']['fp']} FN={totals['Chemical']['fn']} P={chemical_p:.3f} R={chemical_r:.3f} F1={chemical_f1:.3f}",
            f"Mode: {mode}",
            f"Scoring: {scoring}",
            f"Scored samples: {scored_count} Skipped: {skipped_count}",
        ]
    )

    metadata = collect_run_metadata()

    mesh_tp = mesh_fp = mesh_fn = 0
    mesh_scored = 0
    for result in results:
        metrics = result.get("relation_metrics_mesh", {})
        if not isinstance(metrics, dict) or metrics.get("skipped"):
            continue
        try:
            mesh_tp += int(metrics.get("tp", 0))
            mesh_fp += int(metrics.get("fp", 0))
            mesh_fn += int(metrics.get("fn", 0))
            mesh_scored += 1
        except (TypeError, ValueError):
            continue
    if mesh_scored:
        mesh_p = mesh_tp / (mesh_tp + mesh_fp) if (mesh_tp + mesh_fp) else 0.0
        mesh_r = mesh_tp / (mesh_tp + mesh_fn) if (mesh_tp + mesh_fn) else 0.0
        mesh_f1 = (
            2 * mesh_p * mesh_r / (mesh_p + mesh_r) if (mesh_p + mesh_r) else 0.0
        )
        overall_relation_metrics_mesh = {
            "tp": mesh_tp,
            "fp": mesh_fp,
            "fn": mesh_fn,
            "precision": mesh_p,
            "recall": mesh_r,
            "f1": mesh_f1,
        }
    else:
        overall_relation_metrics_mesh = {
            "skipped": True,
            "reason": "no mesh ids available",
        }

    results_jsonl_path = output_dir / "batch_results.jsonl"
    save_result_jsonl(results, str(results_jsonl_path))
    error_cases_path = output_dir / "error_cases.jsonl"

    def _relation_f1(item):
        metrics = item.get("relation_metrics") or {}
        value = metrics.get("f1", 0.0)
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    error_cases = sorted(error_candidates, key=_relation_f1)[:20]
    with error_cases_path.open("w", encoding="utf-8") as handle:
        for item in error_cases:
            payload = {
                "doc_id": item.get("doc_id"),
                "text_snippet": item.get("text_snippet", ""),
                "relation_metrics": item.get("relation_metrics") or {},
                "gold_relations": item.get("gold_relations", []),
                "pred_relations": item.get("pred_relations", []),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    return {
        "summary_text": summary_text,
        "report_files": [str(output_path), str(csv_path)],
        "results": results,
        "results_jsonl_path": str(results_jsonl_path),
        "error_cases_path": str(error_cases_path),
        "overall_relation_metrics_text": {},
        "overall_relation_metrics_mesh": overall_relation_metrics_mesh,
        "metadata": metadata,
        "error": "",
    }


def clear_chat():
    return (
        "",  # trace_text
        {"Disease": [], "Chemical": []},  # gold_by_type
        {"Disease": [], "Chemical": []},  # pred_by_type
        [],  # disease_candidates_table
        [],  # chemical_candidates_table
        [],  # history
        {"text": "", "entities": []},  # highlighted_text
        {},  # mesh_linking_summary
        [],  # pred_relations_json
        [],  # pred_rel_table
        None,  # rel_index
        "",  # relation_full_evidence
        {},  # relation_metrics
        {},  # relation_metrics_mesh
        [],  # relation_fp
        [],  # relation_fn
        "",  # test_error
        [],  # relations_state
        [],  # entity_metrics_table
        [],  # relation_metrics_table
        [],  # mesh_linking_table
        [],  # gold_by_type_table
        [],  # pred_by_type_table
        {"text": "", "entities": []},  # highlighted_view
        [],  # gold_rel_table
        [],  # pred_relations_table
        [],  # relation_fp_table
        [],  # relation_fn_table
        "",  # run_summary_config_md
        "",  # run_summary_outputs_md
        "",  # run_summary_quality_md
        "",  # run_summary_entity_metrics_md
        [],  # gold_entities_json
        [],  # pred_entities_json
        [],  # gold_relations_json
    )


def build_ui():
    cfg = load_config()
    retrieval_cfg = cfg["retrieval"]
    outputs = {}

    with gr.Blocks(title="BioRAG IE Demo") as demo:
        gr.Markdown("# BioRAG Information Extraction Demo")

        with gr.Tab("Test Runner"):
            with gr.Row():
                with gr.Column(scale=2):
                    sample_idx = gr.Number(label="Test sample index", value=0, precision=0)
                    load_btn = gr.Button("Load sample")
                    doc_text = gr.Textbox(label="Document text", lines=8)
                    gold_entities = gr.State([])
                    gold_relations = gr.State([])
                    top_k = gr.Slider(
                        minimum=1,
                        maximum=50,
                        step=1,
                        value=10,
                        label="Top-K retrieval",
                    )
                    max_candidates = gr.Number(
                        label="Max candidates",
                        value=200,
                        precision=0,
                    )
                    scoring = gr.Dropdown(
                        choices=["set_level", "span_exact", "span_relaxed"],
                        value="set_level",
                        label="Scoring",
                    )
                    min_rel_conf = gr.Slider(
                        minimum=0,
                        maximum=1,
                        value=0.0,
                        step=0.01,
                        label="Min relation confidence",
                    )
                    run_btn = gr.Button("Run extraction")
                    clear_btn = gr.Button("Clear chat")

                with gr.Column(scale=3):
                    run_summary_config_md = gr.Markdown()
                    run_summary_outputs_md = gr.Markdown()
                    run_summary_quality_md = gr.Markdown()
                    run_summary_entity_metrics_md = gr.Markdown(
                        label="Entity Metrics (Overall/Disease/Chemical P/R/F1)"
                    )
                    # Candidates tables (no inline summary text per UI request).
                    with gr.Accordion("Disease candidates", open=False):
                        disease_candidates_table = gr.Dataframe(
                            label="Disease candidates",
                            headers=["rank", "candidate"],
                            value=[],
                            interactive=False,
                        )
                    with gr.Accordion("Chemical candidates", open=False):
                        chemical_candidates_table = gr.Dataframe(
                            label="Chemical candidates",
                            headers=["rank", "candidate"],
                            value=[],
                            interactive=False,
                        )
                    highlighted_text = gr.HighlightedText(
                        label="Highlighted text",
                        show_legend=True,
                        color_map={"Disease": "#ff8b8b", "Chemical": "#ffd66e"},
                    )
                    gr.Markdown("Raw outputs moved to Run Report > JSON.")
                    test_error = gr.Textbox(label="Error", lines=2)

            history = gr.State([])
            relations_state = gr.State([])

            load_btn.click(
                load_sample,
                inputs=[sample_idx],
                outputs=[doc_text, gold_entities, gold_relations, test_error],
            )
            def _run_extraction_ui(
                doc_text_value,
                gold_entities_value,
                gold_relations_value,
                top_k_value,
                max_candidates_value,
                scoring_value,
                min_rel_conf_value,
                history_value,
            ):
                try:
                    result = run_extraction_result(
                        doc_text_value,
                        gold_entities_value,
                        gold_relations=gold_relations_value,
                        top_k=top_k_value,
                        max_candidates=max_candidates_value,
                        scoring=scoring_value,
                        min_rel_conf=min_rel_conf_value,
                        history=history_value,
                    )
                    params = {
                        "top_k": top_k_value,
                        "max_candidates": max_candidates_value,
                        "scoring_mode": scoring_value,
                        "min_rel_conf": min_rel_conf_value,
                    }
                    summary_md1, summary_md2, summary_md3, summary_md4 = (
                        build_run_summary_blocks(
                            result.get("trace", {}),
                            result,
                            params,
                        )
                    )
                    pred_relations = result.get("pred_relations", [])
                    pred_entities = result.get("pred_entities", [])
                    table_rows, rel_options = format_relations_table(
                        pred_relations, pred_entities
                    )
                    rel_default = rel_options[0] if rel_options else None
                    evidence_text = ""
                    if pred_relations:
                        first_rel = pred_relations[0]
                        if isinstance(first_rel, dict):
                            evidence_text = str(first_rel.get("evidence", ""))
                    candidates_text = result.get("candidates_text", "")
                    candidates_by_type = _parse_candidates_text(candidates_text)
                    disease_list = candidates_by_type.get("Disease", [])
                    chemical_list = candidates_by_type.get("Chemical", [])
                    effective_steps = result.get("trace", {}).get("effective_steps", {})

                    def _resolve_top_n(ui_value, steps_cfg):
                        try:
                            value = int(ui_value)
                        except (TypeError, ValueError):
                            value = None
                        if value is not None and value > 0:
                            return value
                        cfg = steps_cfg if isinstance(steps_cfg, dict) else {}
                        if isinstance(cfg.get("pipeline"), dict):
                            cfg = cfg.get("pipeline", {})
                        candidates_cfg = cfg.get("candidates", {}) if isinstance(cfg.get("candidates", {}), dict) else {}
                        steps_max_d = candidates_cfg.get("max_candidates_disease")
                        steps_max_c = candidates_cfg.get("max_candidates_chemical")
                        steps_max_all = candidates_cfg.get("max_candidates")
                        values = []
                        for item in (steps_max_d, steps_max_c):
                            if isinstance(item, int) and item > 0:
                                values.append(item)
                        if values:
                            return max(values)
                        if isinstance(steps_max_all, int) and steps_max_all > 0:
                            return steps_max_all
                        return None

                    effective_top_n = _resolve_top_n(max_candidates_value, effective_steps)
                    if effective_top_n is None:
                        effective_top_n = max(len(disease_list), len(chemical_list))
                    disease_rows = result.get("disease_candidates_rows")
                    if not isinstance(disease_rows, list):
                        disease_rows = candidates_to_rows(disease_list, effective_top_n)
                    chemical_rows = result.get("chemical_candidates_rows")
                    if not isinstance(chemical_rows, list):
                        chemical_rows = candidates_to_rows(chemical_list, effective_top_n)
                    return (
                        result.get("trace_text", ""),
                        result.get("gold_entities_by_type", {"Disease": [], "Chemical": []}),
                        result.get("pred_entities_by_type", {"Disease": [], "Chemical": []}),
                        disease_rows,
                        chemical_rows,
                        result.get("history", []),
                        result.get("highlighted_view", {"text": "", "entities": []}),
                        result.get("trace", {}).get("mesh_linking", {}),
                        pred_relations,
                        table_rows,
                        gr.update(choices=rel_options, value=rel_default),
                        evidence_text,
                        result.get("relation_metrics", {}),
                        result.get("relation_metrics_mesh", {}),
                        result.get("relation_fp", []),
                        result.get("relation_fn", []),
                        result.get("error", ""),
                        pred_relations,
                        parse_entity_metrics_text(result.get("entity_metrics", "")),
                        parse_relation_metrics_dict(result.get("relation_metrics", {})),
                        mesh_summary_to_rows(result.get("mesh_linking_summary", {})),
                        by_type_spans_to_rows(
                            result.get("gold_entities_by_type", {"Disease": [], "Chemical": []})
                        ),
                        by_type_spans_to_rows(
                            result.get("pred_entities_by_type", {"Disease": [], "Chemical": []})
                        ),
                        result.get("highlighted_view", {"text": "", "entities": []}),
                        gold_relations_to_rows(
                            gold_relations_value if isinstance(gold_relations_value, list) else [],
                            gold_entities_value if isinstance(gold_entities_value, list) else [],
                        ),
                        pred_relations_to_rows(
                            pred_relations if isinstance(pred_relations, list) else [],
                            pred_entities if isinstance(pred_entities, list) else [],
                        ),
                        fpfn_to_rows(result.get("relation_fp", [])),
                        fpfn_to_rows(result.get("relation_fn", [])),
                        summary_md1,
                        summary_md2,
                        summary_md3,
                        summary_md4,
                        gold_entities_value if isinstance(gold_entities_value, list) else [],
                        result.get("pred_entities", []) if isinstance(result.get("pred_entities", []), list) else [],
                        gold_relations_value if isinstance(gold_relations_value, list) else [],
                    )
                except Exception as exc:
                    _log_ui_error(exc)
                    return (
                        "",
                        {"Disease": [], "Chemical": []},
                        {"Disease": [], "Chemical": []},
                        [],
                        [],
                        history_value or [],
                        {"text": "", "entities": []},
                        {},
                        [],
                        [],
                        gr.update(choices=[], value=None),
                        "",
                        {},
                        {},
                        [],
                        [],
                        f"Error: {exc}",
                        [],
                        [],
                        [],
                        [],
                        [],
                        [],
                        [],
                        {"text": "", "entities": []},
                        [],
                        [],
                        [],
                        [],
                        "",
                        "",
                        "",
                        "",
                        [],
                        [],
                        [],
                    )

            def _select_relation_evidence(choice_value, rels):
                if not choice_value or not rels:
                    return ""
                try:
                    idx = int(str(choice_value).split(":", 1)[0])
                except (TypeError, ValueError):
                    idx = 0
                idx = max(0, min(idx, len(rels) - 1))
                rel = rels[idx] if isinstance(rels[idx], dict) else {}
                return str(rel.get("evidence", ""))

            def _select_relation_row(rels, evt: gr.SelectData):
                try:
                    idx = evt.index
                    if isinstance(idx, (list, tuple)) and idx:
                        idx = idx[0]
                    if not isinstance(idx, int):
                        return ""
                    rels_list = rels if isinstance(rels, list) else []
                    if idx < 0 or idx >= len(rels_list):
                        return ""
                    rel = rels_list[idx] if isinstance(rels_list[idx], dict) else {}
                    return str(rel.get("evidence", ""))
                except Exception:
                    return ""
        with gr.Tab("Editable Steps"):
            steps_code = gr.Code(value=load_steps_text(), language="yaml", label="Pipeline steps")
            save_steps_btn = gr.Button("Save steps")
            save_status = gr.Textbox(label="Status")

            save_steps_btn.click(save_steps_text, inputs=[steps_code], outputs=[save_status])

        with gr.Tab("Run Report"):
            with gr.Tabs():
                with gr.Tab("Overview"):
                    outputs["entity_metrics_table"] = gr.Dataframe(
                        headers=["scope", "precision", "recall", "f1"],
                        value=[],
                        label="Entity metrics",
                    )
                    outputs["relation_metrics_table"] = gr.Dataframe(
                        headers=["tp", "fp", "fn", "precision", "recall", "f1"],
                        value=[],
                        label="Relation metrics",
                    )
                    outputs["mesh_linking_table"] = gr.Dataframe(
                        headers=["enabled", "linked", "total", "source", "min_freq"],
                        value=[],
                        label="MeSH linking summary",
                    )
                with gr.Tab("Entities"):
                    outputs["gold_by_type_table"] = gr.Dataframe(
                        headers=["type", "text", "start", "end"],
                        value=[],
                        label="Gold (Disease/Chemical)",
                    )
                    outputs["pred_by_type_table"] = gr.Dataframe(
                        headers=["type", "text", "start", "end"],
                        value=[],
                        label="Predicted (Disease/Chemical)",
                    )
                    outputs["highlighted_view"] = gr.HighlightedText(
                        label="Highlighted text",
                        show_legend=True,
                        color_map={"Disease": "#ff8b8b", "Chemical": "#ffd66e"},
                    )
                with gr.Tab("Relations"):
                    outputs["gold_rel_table"] = gr.Dataframe(
                        headers=["type", "arg1_text", "arg2_text", "arg1_id", "arg2_id"],
                        value=[],
                        label="Gold relations",
                    )
                    pred_rel_table = gr.Dataframe(
                        headers=[
                            "chemical_text",
                            "disease_text",
                            "confidence",
                            "evidence_snippet",
                        ],
                        label="Relation table",
                    )
                    outputs["pred_relations_table"] = gr.Dataframe(
                        headers=["type", "arg1_text", "arg2_text", "confidence", "evidence_snip"],
                        value=[],
                        label="Predicted relations (CID)",
                    )
                    outputs["relation_fp_table"] = gr.Dataframe(
                        headers=["type", "arg1_text", "arg2_text", "evidence"],
                        value=[],
                        label="Relation false positives",
                    )
                    outputs["relation_fn_table"] = gr.Dataframe(
                        headers=["type", "arg1_text", "arg2_text", "evidence"],
                        value=[],
                        label="Relation false negatives",
                    )
                    rel_index = gr.Dropdown(label="Relation index", choices=[])
                    relation_full_evidence = gr.Textbox(
                        label="Evidence (full)",
                        value="",
                        lines=10,
                        interactive=False,
                    )
                with gr.Tab("JSON"):
                    with gr.Accordion("Trace (text)", open=False):
                        outputs["trace"] = gr.Textbox(label="Trace", lines=10)
                    with gr.Accordion("Gold entities (raw)", open=False):
                        outputs["gold_entities_json"] = gr.JSON(label="Gold entities (raw)", value=[])
                    with gr.Accordion("Predicted entities (raw)", open=False):
                        outputs["pred_entities_json"] = gr.JSON(label="Predicted entities (raw)", value=[])
                    with gr.Accordion("Gold relations (raw)", open=False):
                        outputs["gold_relations_json"] = gr.JSON(label="Gold relations (raw)", value=[])
                    with gr.Accordion("Pred relations (raw)", open=False):
                        outputs["pred_relations_json"] = gr.JSON(label="Pred relations (raw)", value=[])
                    with gr.Accordion("Gold (Disease/Chemical)", open=False):
                        outputs["gold_by_type"] = gr.JSON(label="Gold (Disease/Chemical)")
                    with gr.Accordion("Predicted (Disease/Chemical)", open=False):
                        outputs["pred_by_type"] = gr.JSON(label="Predicted (Disease/Chemical)")
                    with gr.Accordion("MeSH linking summary", open=False):
                        outputs["mesh_linking_summary"] = gr.JSON(
                            label="MeSH Linking Summary", value={}
                        )
                    with gr.Accordion("Relation metrics", open=False):
                        relation_metrics = gr.JSON(label="Relation metrics", value={})
                    with gr.Accordion("Relation metrics (MeSH)", open=False):
                        relation_metrics_mesh = gr.JSON(label="Relation metrics (MeSH)", value={})
                    with gr.Accordion("Relation FP", open=False):
                        outputs["relation_fp"] = gr.JSON(label="Relation FP", value=[])
                    with gr.Accordion("Relation FN", open=False):
                        outputs["relation_fn"] = gr.JSON(label="Relation FN", value=[])

        run_btn.click(
            _run_extraction_ui,
            inputs=[
                doc_text,
                gold_entities,
                gold_relations,
                top_k,
                max_candidates,
                scoring,
                min_rel_conf,
                history,
            ],
            outputs=[
                outputs["trace"],
                outputs["gold_by_type"],
                outputs["pred_by_type"],
                disease_candidates_table,
                chemical_candidates_table,
                history,
                highlighted_text,
                outputs["mesh_linking_summary"],
                outputs["pred_relations_json"],
                pred_rel_table,
                rel_index,
                relation_full_evidence,
                relation_metrics,
                relation_metrics_mesh,
                outputs["relation_fp"],
                outputs["relation_fn"],
                test_error,
                relations_state,
                outputs["entity_metrics_table"],
                outputs["relation_metrics_table"],
                outputs["mesh_linking_table"],
                outputs["gold_by_type_table"],
                outputs["pred_by_type_table"],
                outputs["highlighted_view"],
                outputs["gold_rel_table"],
                outputs["pred_relations_table"],
                outputs["relation_fp_table"],
                outputs["relation_fn_table"],
                run_summary_config_md,
                run_summary_outputs_md,
                run_summary_quality_md,
                run_summary_entity_metrics_md,
                outputs["gold_entities_json"],
                outputs["pred_entities_json"],
                outputs["gold_relations_json"],
            ],
        )
        rel_index.change(
            _select_relation_evidence,
            inputs=[rel_index, relations_state],
            outputs=[relation_full_evidence],
        )
        pred_rel_table.select(
            _select_relation_row,
            inputs=[relations_state],
            outputs=[relation_full_evidence],
        )
        clear_btn.click(
            clear_chat,
            outputs=[
                outputs["trace"],
                outputs["gold_by_type"],
                outputs["pred_by_type"],
                disease_candidates_table,
                chemical_candidates_table,
                history,
                highlighted_text,
                outputs["mesh_linking_summary"],
                outputs["pred_relations_json"],
                pred_rel_table,
                rel_index,
                relation_full_evidence,
                relation_metrics,
                relation_metrics_mesh,
                outputs["relation_fp"],
                outputs["relation_fn"],
                test_error,
                relations_state,
                outputs["entity_metrics_table"],
                outputs["relation_metrics_table"],
                outputs["mesh_linking_table"],
                outputs["gold_by_type_table"],
                outputs["pred_by_type_table"],
                outputs["highlighted_view"],
                outputs["gold_rel_table"],
                outputs["pred_relations_table"],
                outputs["relation_fp_table"],
                outputs["relation_fn_table"],
                run_summary_config_md,
                run_summary_outputs_md,
                run_summary_quality_md,
                run_summary_entity_metrics_md,
                outputs["gold_entities_json"],
                outputs["pred_entities_json"],
                outputs["gold_relations_json"],
            ],
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch()
