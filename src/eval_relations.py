import re


def normalize_text(value):
    """Normalize text for relation scoring (text-based; can be upgraded to MeSH-ID)."""
    if value is None:
        return ""
    text = str(value).lower()
    # Remove punctuation, collapse whitespace.
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_mesh_ids(entity):
    mesh_ids = set()
    if not isinstance(entity, dict):
        return mesh_ids
    mesh_id = entity.get("mesh_id")
    if mesh_id is not None:
        mesh_ids.add(str(mesh_id))
        return mesh_ids
    normalized = entity.get("normalized", [])
    if not isinstance(normalized, (list, tuple)):
        return mesh_ids
    for item in normalized:
        if not isinstance(item, dict):
            continue
        db_name = item.get("db_name")
        if not isinstance(db_name, str):
            continue
        if db_name.lower() != "mesh":
            continue
        db_id = item.get("db_id")
        if db_id is None:
            continue
        mesh_ids.add(str(db_id))
    return mesh_ids


def relation_key_mesh(rel, entities):
    if not isinstance(rel, dict):
        return set()
    head_idx = rel.get("head")
    tail_idx = rel.get("tail")
    if not isinstance(head_idx, int) or not isinstance(tail_idx, int):
        return set()
    if head_idx < 0 or tail_idx < 0:
        return set()
    if head_idx >= len(entities) or tail_idx >= len(entities):
        return set()
    head = entities[head_idx] if isinstance(entities[head_idx], dict) else {}
    tail = entities[tail_idx] if isinstance(entities[tail_idx], dict) else {}
    head_ids = get_mesh_ids(head)
    tail_ids = get_mesh_ids(tail)
    if not head_ids or not tail_ids:
        return set()
    rel_type = rel.get("type", "")
    return {(rel_type, hid, tid) for hid in head_ids for tid in tail_ids}


def relation_key(rel, entities, mode="text"):
    if mode != "text":
        raise ValueError(f"Unsupported relation scoring mode: {mode}")
    if not isinstance(rel, dict):
        return None
    rel_type = rel.get("type", "")
    head_idx = rel.get("head")
    tail_idx = rel.get("tail")
    if not isinstance(head_idx, int) or not isinstance(tail_idx, int):
        return None
    if head_idx < 0 or tail_idx < 0:
        return None
    if head_idx >= len(entities) or tail_idx >= len(entities):
        return None
    head = entities[head_idx] if isinstance(entities[head_idx], dict) else {}
    tail = entities[tail_idx] if isinstance(entities[tail_idx], dict) else {}
    head_text = head.get("text", "")
    tail_text = tail.get("text", "")
    return (rel_type, normalize_text(head_text), normalize_text(tail_text))


def score_relations(
    pred_relations,
    gold_relations,
    pred_entities,
    gold_entities,
    mode="text",
):
    # Text-normalized relation scoring; MeSH-ID metrics are computed in parallel.
    pred_map = {}
    for rel in pred_relations or []:
        key = relation_key(rel, pred_entities or [], mode=mode)
        if key is None:
            continue
        pred_map.setdefault(key, []).append(rel)
    gold_map = {}
    for rel in gold_relations or []:
        key = relation_key(rel, gold_entities or [], mode=mode)
        if key is None:
            continue
        gold_map.setdefault(key, []).append(rel)

    pred_set = set(pred_map.keys())
    gold_set = set(gold_map.keys())
    tp_set = pred_set & gold_set
    fp_set = pred_set - gold_set
    fn_set = gold_set - pred_set

    tp = len(tp_set)
    fp = len(fp_set)
    fn = len(fn_set)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    false_positives = []
    for key in fp_set:
        rel = pred_map.get(key, [{}])[0]
        false_positives.append({"key": key, "evidence": rel.get("evidence", "")})

    false_negatives = []
    for key in fn_set:
        rel = gold_map.get(key, [{}])[0]
        false_negatives.append({"key": key, "evidence": rel.get("evidence", "")})

    pred_set_mesh = set()
    for rel in pred_relations or []:
        pred_set_mesh.update(relation_key_mesh(rel, pred_entities or []))
    gold_set_mesh = set()
    for rel in gold_relations or []:
        gold_set_mesh.update(relation_key_mesh(rel, gold_entities or []))

    if pred_set_mesh or gold_set_mesh:
        tp_mesh = len(pred_set_mesh & gold_set_mesh)
        fp_mesh = len(pred_set_mesh - gold_set_mesh)
        fn_mesh = len(gold_set_mesh - pred_set_mesh)
        precision_mesh = tp_mesh / (tp_mesh + fp_mesh) if (tp_mesh + fp_mesh) else 0.0
        recall_mesh = tp_mesh / (tp_mesh + fn_mesh) if (tp_mesh + fn_mesh) else 0.0
        f1_mesh = (
            2 * precision_mesh * recall_mesh / (precision_mesh + recall_mesh)
            if (precision_mesh + recall_mesh)
            else 0.0
        )
        mesh_metrics = {
            "tp": tp_mesh,
            "fp": fp_mesh,
            "fn": fn_mesh,
            "precision": precision_mesh,
            "recall": recall_mesh,
            "f1": f1_mesh,
        }
    else:
        mesh_metrics = {"skipped": True, "reason": "no mesh ids available"}

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "mesh_metrics": mesh_metrics,
    }
