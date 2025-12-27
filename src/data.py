from pathlib import Path
import re

from datasets import load_dataset

from .utils import (
    dataset_slug,
    detokenize,
    read_jsonl,
    write_jsonl,
)


def _resolve_id2label(dataset_split, tags_field, id2label):
    if id2label:
        if isinstance(id2label, dict):
            max_id = max(int(k) for k in id2label)
            labels = [None] * (max_id + 1)
            for key, value in id2label.items():
                labels[int(key)] = value
            if any(label is None for label in labels):
                raise ValueError("id2label mapping is missing indices.")
            return labels
        return list(id2label)

    feature = dataset_split.features.get(tags_field)
    if feature is None:
        raise KeyError(f"Missing tags field '{tags_field}' in dataset split.")

    label_feature = getattr(feature, "feature", None)
    names = getattr(label_feature, "names", None) if label_feature else None
    if names:
        return list(names)

    names = getattr(feature, "names", None)
    if names:
        return list(names)

    raise ValueError(
        "Label mapping not found in dataset features. Provide dataset.id2label in config."
    )


def resolve_processed_dir(base_dir, dataset_name):
    if not base_dir:
        return None
    base_dir = Path(base_dir)
    return base_dir / dataset_slug(dataset_name)


def _get_doc_id(row, idx):
    for key in ("id", "doc_id", "document_id", "sentence_id"):
        if key in row:
            return str(row[key])
    return str(idx)


def _normalize_entity_list(entities):
    normalized = []
    for ent in entities or []:
        if isinstance(ent, dict):
            normalized_ent = {
                "text": ent.get("text", ""),
                "type": ent.get("type", "Unknown"),
                "start": ent.get("start", -1),
                "end": ent.get("end", -1),
            }
            for key, value in ent.items():
                if key in normalized_ent:
                    continue
                normalized_ent[key] = value
            normalized.append(normalized_ent)
        else:
            normalized.append(
                {"text": str(ent), "type": "Unknown", "start": -1, "end": -1}
            )
    return normalized


def _assign_spans_to_entities(text: str, entities: list[dict]) -> list[dict]:
    assigned = []
    used_spans = set()
    for ent in entities or []:
        if not isinstance(ent, dict):
            ent = {"text": str(ent), "type": "Unknown", "start": -1, "end": -1}
        ent_copy = dict(ent)
        ent_text = str(ent_copy.get("text", "")).strip()
        start = ent_copy.get("start", -1)
        end = ent_copy.get("end", -1)
        if isinstance(start, int) and isinstance(end, int) and start >= 0 and end > start:
            used_spans.add((start, end))
            assigned.append(ent_copy)
            continue
        if not ent_text:
            assigned.append(ent_copy)
            continue
        pattern = re.compile(re.escape(ent_text), flags=re.IGNORECASE)
        for match in pattern.finditer(text):
            span = (match.start(), match.end())
            if span in used_spans:
                continue
            ent_copy["start"], ent_copy["end"] = span
            used_spans.add(span)
            break
        assigned.append(ent_copy)
    return assigned


def _extract_typed_entities(tokens, tag_ids, id2label):
    entities = []
    current_tokens = []
    current_type = None

    def flush():
        if current_tokens:
            entities.append(
                {
                    "text": detokenize(current_tokens),
                    "type": current_type or "Unknown",
                    "start": -1,
                    "end": -1,
                }
            )

    for token, tag_id in zip(tokens, tag_ids):
        label = id2label[tag_id]
        if label.startswith("B-"):
            flush()
            current_tokens = [token]
            current_type = label[2:]
        elif label.startswith("I-"):
            ent_type = label[2:]
            if current_tokens and current_type == ent_type:
                current_tokens.append(token)
            else:
                flush()
                current_tokens = [token]
                current_type = ent_type
        else:
            flush()
            current_tokens = []
            current_type = None

    flush()
    return entities


def _first_offset(offsets):
    # BigBio offsets can be [[start, end], ...] or [[(start, end), ...], ...].
    if not offsets:
        return -1, -1
    first = offsets[0]
    if isinstance(first, (list, tuple)) and len(first) == 2:
        try:
            return int(first[0]), int(first[1])
        except (TypeError, ValueError):
            return -1, -1
    if isinstance(first, (list, tuple)) and first:
        nested = first[0]
        if isinstance(nested, (list, tuple)) and len(nested) == 2:
            try:
                return int(nested[0]), int(nested[1])
            except (TypeError, ValueError):
                return -1, -1
    return -1, -1


def _build_text_from_passages(passages):
    if not passages:
        return ""
    spans = []
    passage_texts = []
    for passage in passages:
        if not isinstance(passage, dict):
            continue
        text_value = passage.get("text", "")
        if isinstance(text_value, list):
            text_value = text_value[0] if text_value else ""
        passage_texts.append(str(text_value))
        start, end = _first_offset(passage.get("offsets", []))
        if start < 0 or end <= start:
            continue
        text_value = str(text_value)
        span_len = end - start
        if len(text_value) < span_len:
            text_value = text_value + (" " * (span_len - len(text_value)))
        elif len(text_value) > span_len:
            text_value = text_value[:span_len]
        spans.append((start, end, text_value))
    if not spans:
        return "\n\n".join(passage_texts)
    spans.sort(key=lambda item: item[0])
    cursor = 0
    chunks = []
    for start, end, text_value in spans:
        if start > cursor:
            chunks.append(" " * (start - cursor))
        chunks.append(text_value)
        cursor = end
    return "".join(chunks)


def _build_docs_bigbio(dataset_split):
    docs = []
    for idx, row in enumerate(dataset_split):
        passages = row.get("passages", [])
        # BigBio passages include offsets; rebuild doc text to align entity spans.
        text = _build_text_from_passages(passages)

        entities = []
        for ent in row.get("entities", []) or []:
            if not isinstance(ent, dict):
                continue
            ent_type = ent.get("type", "Unknown")
            if isinstance(ent_type, (list, tuple)):
                ent_type = ent_type[0] if ent_type else "Unknown"
            ent_text = ent.get("text", "")
            if isinstance(ent_text, (list, tuple)):
                ent_text = ent_text[0] if ent_text else ""
            start, end = _first_offset(ent.get("offsets", []))
            ent_dict = {
                "id": ent.get("id"),
                "type": ent_type or "Unknown",
                "text": ent_text,
                "start": start,
                "end": end,
            }
            if "normalized" in ent:
                ent_dict["normalized"] = ent.get("normalized")
            entities.append(ent_dict)

        id_to_index = {ent.get("id"): i for i, ent in enumerate(entities) if ent.get("id") is not None}
        relations = []
        for rel in row.get("relations", []) or []:
            if not isinstance(rel, dict):
                continue
            arg1_id = rel.get("arg1_id")
            arg2_id = rel.get("arg2_id")
            if arg1_id not in id_to_index or arg2_id not in id_to_index:
                # Skip relations without valid entity mapping to keep pipeline stable.
                continue
            rel_dict = dict(rel)
            rel_dict["arg1_id"] = arg1_id
            rel_dict["arg2_id"] = arg2_id
            rel_dict["head"] = id_to_index[arg1_id]
            rel_dict["tail"] = id_to_index[arg2_id]
            relations.append(rel_dict)

        doc_id = _get_doc_id(row, idx)
        docs.append({"id": doc_id, "text": text, "entities": entities, "relations": relations})
    return docs


def _build_docs(dataset_split, tokens_field, tags_field, id2label):
    docs = []
    for idx, row in enumerate(dataset_split):
        tokens = row[tokens_field]
        tags = row[tags_field]
        text = detokenize(tokens)
        entities = _extract_typed_entities(tokens, tags, id2label)
        entities = _assign_spans_to_entities(text, entities)
        doc_id = _get_doc_id(row, idx)
        docs.append({"id": doc_id, "text": text, "entities": entities})
    return docs


def load_bio_dataset(
    dataset_name,
    cache_dir,
    tokens_field="tokens",
    tags_field="ner_tags",
    id2label=None,
    processed_dir=None,
    trust_remote_code=False,
    dataset_config=None,
):
    processed_dir = Path(processed_dir) if processed_dir else None
    docs_by_split = {}

    if processed_dir and processed_dir.exists():
        cached = list(processed_dir.glob("*.jsonl"))
        if cached:
            for path in cached:
                rows = read_jsonl(path)
                for row in rows:
                    row["entities"] = _normalize_entity_list(row.get("entities", []))
                    row["relations"] = row.get("relations", [])
                    row["entities"] = _assign_spans_to_entities(
                        row.get("text", ""), row["entities"]
                    )
                docs_by_split[path.stem] = rows
            return docs_by_split

    dataset = load_dataset(
        dataset_name,
        dataset_config,
        cache_dir=cache_dir,
        trust_remote_code=trust_remote_code,
    )
    splits = [split for split in ["train", "validation", "test"] if split in dataset]

    for split in splits:
        features = dataset[split].features
        if tokens_field in features and tags_field in features:
            id2label = _resolve_id2label(dataset["train"], tags_field, id2label)
            docs_by_split[split] = _build_docs(
                dataset[split], tokens_field, tags_field, id2label
            )
        elif {"passages", "entities", "relations"}.issubset(set(features.keys())):
            docs_by_split[split] = _build_docs_bigbio(dataset[split])
        else:
            raise ValueError(
                "Unsupported dataset schema: expected tokens/tags or BigBio passages/entities/relations."
            )

    if processed_dir:
        processed_dir.mkdir(parents=True, exist_ok=True)
        for split, rows in docs_by_split.items():
            write_jsonl(processed_dir / f"{split}.jsonl", rows)

    return docs_by_split
