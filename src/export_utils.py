import datetime
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys


def save_result_jsonl(results, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        metadata = collect_run_metadata()
        meta_payload = {"_type": "metadata"}
        if isinstance(metadata, dict):
            meta_payload.update(metadata)
        handle.write(json.dumps(meta_payload, ensure_ascii=False) + "\n")
        for item in results or []:
            result = item if isinstance(item, dict) else {}
            pred_entities = result.get("pred_entities", [])
            pred_relations = result.get("pred_relations", [])
            gold_entities = result.get("gold_entities", [])
            gold_relations = result.get("gold_relations", [])
            doc_id = (
                result.get("doc_id")
                or result.get("id")
                or result.get("document_id")
            )
            text = result.get("text", "")
            text_snippet = text[:300] if isinstance(text, str) else ""

            retrieval_top_k = None
            retrieval_cfg = result.get("retrieval", {})
            if isinstance(retrieval_cfg, dict):
                retrieval_top_k = retrieval_cfg.get("top_k")
            if retrieval_top_k is None:
                trace_text = result.get("trace")
                if isinstance(trace_text, str):
                    marker = "top_k="
                    idx = trace_text.find(marker)
                    if idx != -1:
                        idx += len(marker)
                        while idx < len(trace_text) and trace_text[idx].isspace():
                            idx += 1
                        digits = []
                        while idx < len(trace_text) and trace_text[idx].isdigit():
                            digits.append(trace_text[idx])
                            idx += 1
                        if digits:
                            try:
                                retrieval_top_k = int("".join(digits))
                            except ValueError:
                                retrieval_top_k = None

            out = {
                "doc_id": doc_id,
                "text_snippet": text_snippet,
                "pred_entities": pred_entities,
                "pred_relations": pred_relations,
                "relation_metrics": result.get("relation_metrics", {}),
                "relation_metrics_text": result.get("relation_metrics_text", {}),
                "relation_metrics_mesh": result.get("relation_metrics_mesh", {}),
                "num_pred_entities": len(pred_entities) if isinstance(pred_entities, list) else 0,
                "num_pred_relations": len(pred_relations) if isinstance(pred_relations, list) else 0,
                "num_gold_entities": len(gold_entities) if isinstance(gold_entities, list) else 0,
                "num_gold_relations": len(gold_relations) if isinstance(gold_relations, list) else 0,
                "timing_ms": result.get("timing_ms"),
                "retrieval_top_k": retrieval_top_k,
                "num_hits": len(result.get("hits", [])) if isinstance(result.get("hits", []), list) else 0,
                "num_candidates": result.get("num_candidates", 0) or 0,
            }
            linked = 0
            total = 0
            if isinstance(pred_entities, list):
                total = len(pred_entities)
                for ent in pred_entities:
                    if isinstance(ent, dict) and ent.get("mesh_id"):
                        linked += 1
            out["mesh_linked_entities"] = {"linked": linked, "total": total}
            for key in ("trace", "rel_trace", "evidence", "hits"):
                if key in result:
                    out[key] = result.get(key)
            handle.write(json.dumps(out, ensure_ascii=False) + "\n")


def collect_run_metadata(
    dataset_name=None,
    dataset_config=None,
    settings_path="config/settings.yaml",
    steps_path=None,
):
    metadata = {}
    try:
        metadata["python_version"] = sys.version.split()[0]
    except Exception:
        metadata["python_version"] = None
    try:
        metadata["platform"] = platform.platform()
    except Exception:
        metadata["platform"] = None
    try:
        metadata["run_timestamp_utc"] = datetime.datetime.utcnow().isoformat() + "Z"
    except Exception:
        metadata["run_timestamp_utc"] = None

    datasets_version = None
    try:
        datasets_version = importlib.metadata.version("datasets")
    except Exception:
        datasets_version = None
    metadata["datasets_version"] = datasets_version

    if dataset_name is None or dataset_config is None:
        parsed_name = None
        parsed_config = None
        try:
            with open(settings_path, "r", encoding="utf-8") as handle:
                in_dataset = False
                dataset_indent = None
                for raw in handle:
                    line = raw.split("#", 1)[0].rstrip("\n")
                    if not line.strip():
                        continue
                    indent = len(line) - len(line.lstrip(" "))
                    stripped = line.strip()
                    if not in_dataset:
                        if stripped == "dataset:":
                            in_dataset = True
                            dataset_indent = indent
                        continue
                    if dataset_indent is not None and indent <= dataset_indent:
                        break
                    if ":" not in stripped:
                        continue
                    key, value = stripped.split(":", 1)
                    key = key.strip()
                    value = value.strip()
                    if value.startswith(("'", "\"")) and value.endswith(("'", "\"")):
                        value = value[1:-1]
                    if key == "name" and parsed_name is None:
                        parsed_name = value
                    elif key == "config" and parsed_config is None:
                        parsed_config = value
        except Exception:
            parsed_name = None
            parsed_config = None
        if dataset_name is None:
            dataset_name = parsed_name
        if dataset_config is None:
            dataset_config = parsed_config
    metadata["dataset_name"] = dataset_name
    metadata["dataset_config"] = dataset_config

    if steps_path is None:
        if os.path.exists("config/steps.yaml"):
            steps_path = "config/steps.yaml"
        elif os.path.exists("steps.yaml"):
            steps_path = "steps.yaml"
    steps_sha = None
    if steps_path:
        try:
            with open(steps_path, "rb") as handle:
                steps_sha = hashlib.sha256(handle.read()).hexdigest()
        except Exception:
            steps_sha = None
    metadata["steps_yaml_sha256"] = steps_sha

    git_commit = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.getcwd(),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            git_commit = proc.stdout.strip() or None
    except Exception:
        git_commit = None
    metadata["git_commit"] = git_commit

    return metadata
