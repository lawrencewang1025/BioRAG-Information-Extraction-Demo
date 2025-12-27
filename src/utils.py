import json
import os
import re
from pathlib import Path

import yaml

_PUNCT_NO_SPACE_BEFORE = re.compile(r"\s+([\.,;:!\?\)\]\}])")
_PUNCT_NO_SPACE_AFTER = re.compile(r"([\(\[\{])\s+")
_APOSTROPHE_FIX = re.compile(r"\s+(['’])")


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(path, data):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_result_jsonl(results, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for item in results or []:
            result = item if isinstance(item, dict) else {}
            doc_id = result.get("doc_id")
            if doc_id is None:
                doc_id = result.get("id")
            text = result.get("text")
            text_snippet = text[:300] if isinstance(text, str) else ""
            payload = {
                "doc_id": doc_id,
                "text_snippet": text_snippet,
                "pred_entities": result.get("pred_entities", []),
                "pred_relations": result.get("pred_relations", []),
                "relation_metrics": result.get("relation_metrics", {}),
            }
            if "text" in result:
                payload["text"] = text
            for key in ("trace", "rel_trace", "evidence", "hits"):
                if key in result:
                    payload[key] = result.get(key)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def detokenize(tokens):
    if not tokens:
        return ""
    text = " ".join(tokens)
    text = _PUNCT_NO_SPACE_BEFORE.sub(r"\1", text)
    text = _PUNCT_NO_SPACE_AFTER.sub(r"\1", text)
    text = _APOSTROPHE_FIX.sub(r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_entities_from_tags(tokens, tag_ids, id2label):
    entities = []
    current = []
    for token, tag_id in zip(tokens, tag_ids):
        label = id2label[tag_id]
        if label.startswith("B-"):
            if current:
                entities.append(detokenize(current))
            current = [token]
        elif label.startswith("I-"):
            if current:
                current.append(token)
            else:
                current = [token]
        else:
            if current:
                entities.append(detokenize(current))
            current = []
    if current:
        entities.append(detokenize(current))
    return entities


def normalize_entity(text):
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\"", "").replace("'", "")
    return text


def dataset_slug(name):
    return name.replace("/", "_")


def resolve_index_path(base_dir, dataset_name):
    base_dir = Path(base_dir)
    return base_dir / f"index_{dataset_slug(dataset_name)}.joblib"
