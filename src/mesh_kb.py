import math
import re


def normalize_mention(value):
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"[\\.,;:()\\[\\]{}]", " ", text)
    text = re.sub(r"\\s+", " ", text)
    return text.strip()


def build_mesh_lexicon(docs, min_freq=1):
    lexicon = {"Chemical": {}, "Disease": {}}
    for doc in docs or []:
        entities = doc.get("entities", []) if isinstance(doc, dict) else []
        for ent in entities or []:
            if not isinstance(ent, dict):
                continue
            ent_type = ent.get("type", "Unknown")
            if ent_type not in ("Chemical", "Disease"):
                continue
            mention = normalize_mention(ent.get("text", ""))
            if not mention:
                continue
            normalized = ent.get("normalized", [])
            if not isinstance(normalized, (list, tuple)):
                continue
            mesh_ids = []
            for item in normalized:
                if not isinstance(item, dict):
                    continue
                db_name = item.get("db_name")
                if not isinstance(db_name, str) or db_name.lower() != "mesh":
                    continue
                db_id = item.get("db_id")
                if db_id is None:
                    continue
                mesh_ids.append(str(db_id))
            if not mesh_ids:
                continue
            bucket = lexicon[ent_type].setdefault(
                mention, {"mesh_id_counts": {}, "top_mesh_id": None, "freq": 0}
            )
            bucket["freq"] += 1
            for mesh_id in mesh_ids:
                bucket["mesh_id_counts"][mesh_id] = (
                    bucket["mesh_id_counts"].get(mesh_id, 0) + 1
                )

    filtered = {"Chemical": {}, "Disease": {}}
    for ent_type, mentions in lexicon.items():
        for mention, payload in mentions.items():
            if payload["freq"] < min_freq:
                continue
            mesh_id_counts = payload.get("mesh_id_counts", {})
            top_mesh_id = None
            if mesh_id_counts:
                top_mesh_id = max(mesh_id_counts.items(), key=lambda kv: kv[1])[0]
            filtered[ent_type][mention] = {
                "mesh_id_counts": mesh_id_counts,
                "top_mesh_id": top_mesh_id,
                "freq": payload.get("freq", 0),
            }
    return filtered


def link_entities_to_mesh(entities, lexicon, min_score=0.0):
    # This mutates the input list in-place and also returns it for convenience.
    if not isinstance(lexicon, dict):
        return entities
    for ent in entities or []:
        if not isinstance(ent, dict):
            continue
        mention = normalize_mention(ent.get("text", ""))
        if not mention:
            continue
        ent_type = ent.get("type", "Unknown")
        if ent_type not in lexicon:
            continue
        entry = lexicon.get(ent_type, {}).get(mention)
        if not isinstance(entry, dict):
            continue
        mesh_id = entry.get("top_mesh_id")
        if not mesh_id:
            continue
        freq = entry.get("freq", 0)
        try:
            score = min(1.0, 0.5 + 0.1 * math.log1p(freq))
        except (TypeError, ValueError):
            score = 0.0
        if score < min_score:
            continue
        ent["mesh_id"] = mesh_id
        ent["mesh_score"] = round(score, 2)
        ent["mesh_source"] = "lexicon_exact"
        normalized = ent.get("normalized")
        if normalized is None or not isinstance(normalized, list):
            normalized = []
            ent["normalized"] = normalized
        normalized.append({"db_name": "MeSH", "db_id": mesh_id})
    return entities
