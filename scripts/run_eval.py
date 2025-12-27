import argparse
import copy
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.data import load_bio_dataset, resolve_processed_dir
from src.rag import RagExtractor, format_hits, load_index, score_entities_by_type
from src.utils import load_yaml, resolve_index_path


def normalize_text(text):
    text = str(text).strip().lower()
    text = re.sub(r"[\\u2010\\u2011\\u2012\\u2013\\u2014\\u2212]", "-", text)
    text = re.sub(r"\\s+", " ", text)
    return text


def _ensure_entities(entities):
    normalized = []
    for ent in entities or []:
        if isinstance(ent, dict):
            normalized.append(
                {"text": ent.get("text", ""), "type": ent.get("type", "Unknown")}
            )
        else:
            normalized.append({"text": str(ent), "type": "Unknown"})
    return normalized


def _group_texts_by_type(entities, enabled_types):
    grouped = {ent_type: [] for ent_type in enabled_types}
    for ent in _ensure_entities(entities):
        ent_type = ent.get("type", "Unknown")
        if ent_type in grouped:
            text = ent.get("text", "")
            if text:
                grouped[ent_type].append(text)
    return grouped


def _prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def score_by_type(gold_entities, pred_entities, enabled_types=("Disease", "Chemical")):
    gold = _ensure_entities(gold_entities)
    pred = _ensure_entities(pred_entities)
    buckets = {t: {"gold": set(), "pred": set()} for t in enabled_types}

    for ent in gold:
        ent_type = ent.get("type", "Unknown")
        if ent_type in buckets:
            text = normalize_text(ent.get("text", ""))
            if text:
                buckets[ent_type]["gold"].add(text)
    for ent in pred:
        ent_type = ent.get("type", "Unknown")
        if ent_type in buckets:
            text = normalize_text(ent.get("text", ""))
            if text:
                buckets[ent_type]["pred"].add(text)

    results = {}
    for ent_type, values in buckets.items():
        gold_set = values["gold"]
        pred_set = values["pred"]
        tp = len(gold_set & pred_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        results[ent_type] = _prf(tp, fp, fn)

    overall_tp = sum(results[t]["tp"] for t in enabled_types)
    overall_fp = sum(results[t]["fp"] for t in enabled_types)
    overall_fn = sum(results[t]["fn"] for t in enabled_types)
    results["overall"] = _prf(overall_tp, overall_fp, overall_fn)
    return results


def apply_mode_overrides(steps: dict, mode: str) -> dict:
    updated = copy.deepcopy(steps or {})
    pipeline = updated.setdefault("pipeline", {})
    extraction = pipeline.setdefault("extraction", {})
    retrieval = pipeline.setdefault("retrieval", {})
    candidates = pipeline.setdefault("candidates", {})

    if mode == "rag_dict":
        extraction["mode"] = "rag_dict"
        retrieval["enabled"] = True
        candidates["enabled"] = True
    elif mode == "dict_only":
        retrieval["enabled"] = False
        candidates["enabled"] = True
    elif mode == "ner_model":
        extraction["mode"] = "ner_model"
        retrieval["enabled"] = False
        candidates["enabled"] = False

    return updated


def _self_test_apply_mode():
    base = {"pipeline": {}}
    return {
        "rag_dict": apply_mode_overrides(base, "rag_dict"),
        "dict_only": apply_mode_overrides(base, "dict_only"),
        "ner_model": apply_mode_overrides(base, "ner_model"),
    }


def evaluate_samples(
    extractor, samples, show_samples=0, top_k=None, steps_cfg=None, scoring_mode="set_level"
):
    enabled_types = ("Disease", "Chemical")
    totals = {t: {"tp": 0, "fp": 0, "fn": 0} for t in enabled_types}

    for i, sample in enumerate(samples):
        text = sample["text"]
        gold_typed = sample.get("entities", [])
        result = extractor.evaluate_sample_typed(
            text, top_k=top_k, steps_cfg=steps_cfg
        )
        pred_typed = result["predicted"]
        gold = gold_typed
        preds = pred_typed

        gold_grouped = _group_texts_by_type(gold, enabled_types)
        pred_grouped = _group_texts_by_type(preds, enabled_types)

        if i < show_samples:
            print(f"Sample {i}")
            print(f"Text: {text[:300]}")
            print(f"Gold(Disease)={gold_grouped['Disease']}")
            print(f"Gold(Chemical)={gold_grouped['Chemical']}")
            print(f"Pred(Disease)={pred_grouped['Disease']}")
            print(f"Pred(Chemical)={pred_grouped['Chemical']}")
            print("Retrieval hits:")
            print(format_hits(result["hits"]))

        if not any(gold_grouped.values()):
            if i < show_samples:
                print("No gold labels for this sample; skip scoring.")
                print("-" * 80)
            continue

        if scoring_mode == "set_level":
            metrics = score_by_type(gold, preds, enabled_types=enabled_types)
        else:
            if not all(isinstance(ent, dict) for ent in gold_typed):
                print(
                    "Warning: span scoring requires typed gold; skip scoring this sample."
                )
                continue
            metrics = score_entities_by_type(
                pred_typed, gold_typed, scoring_mode=scoring_mode
            )
        for ent_type in enabled_types:
            totals[ent_type]["tp"] += metrics[ent_type]["tp"]
            totals[ent_type]["fp"] += metrics[ent_type]["fp"]
            totals[ent_type]["fn"] += metrics[ent_type]["fn"]

        if i < show_samples:
            print("-" * 80)

    overall = _prf(
        totals["Disease"]["tp"] + totals["Chemical"]["tp"],
        totals["Disease"]["fp"] + totals["Chemical"]["fp"],
        totals["Disease"]["fn"] + totals["Chemical"]["fn"],
    )
    disease = _prf(
        totals["Disease"]["tp"], totals["Disease"]["fp"], totals["Disease"]["fn"]
    )
    chemical = _prf(
        totals["Chemical"]["tp"], totals["Chemical"]["fp"], totals["Chemical"]["fn"]
    )
    return {"overall": overall, "Disease": disease, "Chemical": chemical}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--index-path", default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--show-samples", type=int, default=2)
    parser.add_argument("--export-matrix", action="store_true")
    parser.add_argument("--out-dir", default="artifacts/reports/matrix")
    parser.add_argument(
        "--mode",
        choices=("rag_dict", "dict_only", "ner_model"),
        default=None,
    )
    parser.add_argument(
        "--scoring",
        choices=("set_level", "span_exact", "span_relaxed"),
        default="set_level",
    )
    parser.add_argument("--modes", default="rag_dict,dict_only,ner_model")
    parser.add_argument(
        "--scorings",
        default="set_level,span_exact,span_relaxed",
    )
    parser.add_argument(
        "--ablation-out", default="artifacts/reports/ablation_summary.csv"
    )
    args = parser.parse_args()

    allowed_modes = ("rag_dict", "dict_only", "ner_model")
    allowed_scorings = ("set_level", "span_exact", "span_relaxed")

    def _parse_list(raw_value, allowed, label):
        raw_items = [item.strip() for item in (raw_value or "").split(",")]
        items = [item for item in raw_items if item]
        if not items:
            parser.error(f"{label} provided but no valid values parsed")
        invalid = [item for item in items if item not in allowed]
        if invalid:
            parser.error(f"Unsupported {label}: {', '.join(invalid)}")
        return items

    modes_arg_provided = "--modes" in sys.argv
    modes_list = None
    if args.export_matrix or modes_arg_provided:
        modes_list = _parse_list(args.modes, allowed_modes, "--modes")

    steps_path = Path("config/steps.yaml")
    fallback_steps = Path("steps.yaml")
    if steps_path.exists():
        steps = load_yaml(str(steps_path))
    elif fallback_steps.exists():
        steps = load_yaml(str(fallback_steps))
    else:
        steps = {}
    base_steps = steps
    if modes_list is None and args.mode is not None:
        steps = apply_mode_overrides(steps, args.mode)
        print(f"Effective MODE = {args.mode}")

    config = load_yaml(args.config)
    dataset_cfg = config["dataset"]
    retrieval_cfg = config["retrieval"]
    extraction_cfg = config["extraction"]

    index_path = (
        Path(args.index_path)
        if args.index_path
        else resolve_index_path("artifacts", dataset_cfg["name"])
    )
    processed_dir = resolve_processed_dir(args.processed_dir, dataset_cfg["name"])
    if index_path.exists():
        extractor = load_index(index_path)
    else:
        docs = load_bio_dataset(
            dataset_cfg["name"],
            dataset_cfg["cache_dir"],
            tokens_field=dataset_cfg.get("tokens_field", "tokens"),
            tags_field=dataset_cfg.get("tags_field", "ner_tags"),
            id2label=dataset_cfg.get("id2label"),
            processed_dir=processed_dir,
            trust_remote_code=dataset_cfg.get("trust_remote_code", False),
        )
        train_docs = docs["train"]
        if retrieval_cfg.get("max_train"):
            train_docs = train_docs[: retrieval_cfg["max_train"]]
        extractor = RagExtractor(
            top_k=retrieval_cfg["top_k"],
            case_sensitive=extraction_cfg["case_sensitive"],
            min_entity_len=extraction_cfg["min_entity_len"],
        )
        extractor.fit(train_docs)

    docs = load_bio_dataset(
        dataset_cfg["name"],
        dataset_cfg["cache_dir"],
        tokens_field=dataset_cfg.get("tokens_field", "tokens"),
        tags_field=dataset_cfg.get("tags_field", "ner_tags"),
        id2label=dataset_cfg.get("id2label"),
        processed_dir=processed_dir,
        trust_remote_code=dataset_cfg.get("trust_remote_code", False),
    )
    test_docs = docs["test"]
    max_test = args.max_test or retrieval_cfg.get("max_test")
    if max_test:
        test_docs = test_docs[:max_test]

    if args.export_matrix:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        max_test_used = len(test_docs)

        def metric_val(metrics, ent_type, field):
            if not metrics or ent_type not in metrics:
                return 0.0
            return float(metrics[ent_type].get(field, 0.0))

        scorings_list = _parse_list(args.scorings, allowed_scorings, "--scorings")
        matrix_rows = []
        generated_files = []

        for scoring in scorings_list:
            rows = []
            for mode in modes_list:
                steps_m = apply_mode_overrides(base_steps, mode)
                metrics = evaluate_samples(
                    extractor,
                    test_docs,
                    show_samples=args.show_samples,
                    top_k=retrieval_cfg["top_k"],
                    steps_cfg=steps_m,
                    scoring_mode=scoring,
                )
                row = {
                    "scoring": scoring,
                    "mode": mode,
                    "max_test": max_test_used,
                    "overall_p": metric_val(metrics, "overall", "precision"),
                    "overall_r": metric_val(metrics, "overall", "recall"),
                    "overall_f1": metric_val(metrics, "overall", "f1"),
                    "disease_p": metric_val(metrics, "Disease", "precision"),
                    "disease_r": metric_val(metrics, "Disease", "recall"),
                    "disease_f1": metric_val(metrics, "Disease", "f1"),
                    "chemical_p": metric_val(metrics, "Chemical", "precision"),
                    "chemical_r": metric_val(metrics, "Chemical", "recall"),
                    "chemical_f1": metric_val(metrics, "Chemical", "f1"),
                }
                rows.append(row)
                matrix_rows.append(
                    {
                        "scoring": scoring,
                        "mode": mode,
                        "max_test": max_test_used,
                        "overall_f1": row["overall_f1"],
                        "disease_f1": row["disease_f1"],
                        "chemical_f1": row["chemical_f1"],
                    }
                )

            ablation_path = out_dir / f"ablation_{scoring}.csv"
            with ablation_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "scoring",
                        "mode",
                        "max_test",
                        "overall_p",
                        "overall_r",
                        "overall_f1",
                        "disease_p",
                        "disease_r",
                        "disease_f1",
                        "chemical_p",
                        "chemical_r",
                        "chemical_f1",
                    ],
                )
                writer.writeheader()
                writer.writerows(rows)
            generated_files.append(ablation_path)

        summary_path = out_dir / "matrix_summary.csv"
        with summary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "scoring",
                    "mode",
                    "max_test",
                    "overall_f1",
                    "disease_f1",
                    "chemical_f1",
                ],
            )
            writer.writeheader()
            writer.writerows(matrix_rows)
        generated_files.append(summary_path)

        print(f"Matrix export out-dir: {out_dir}")
        for path in generated_files:
            print(path)
        return

    if modes_list:
        output_path = Path(args.ablation_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        max_test_used = len(test_docs)

        def metric_val(metrics, ent_type, field):
            if not metrics or ent_type not in metrics:
                return 0.0
            return float(metrics[ent_type].get(field, 0.0))

        rows = []
        for mode in modes_list:
            steps_m = apply_mode_overrides(base_steps, mode)
            metrics = evaluate_samples(
                extractor,
                test_docs,
                show_samples=args.show_samples,
                top_k=retrieval_cfg["top_k"],
                steps_cfg=steps_m,
                scoring_mode=args.scoring,
            )
            rows.append(
                {
                    "scoring": args.scoring,
                    "mode": mode,
                    "max_test": max_test_used,
                    "overall_p": metric_val(metrics, "overall", "precision"),
                    "overall_r": metric_val(metrics, "overall", "recall"),
                    "overall_f1": metric_val(metrics, "overall", "f1"),
                    "disease_p": metric_val(metrics, "Disease", "precision"),
                    "disease_r": metric_val(metrics, "Disease", "recall"),
                    "disease_f1": metric_val(metrics, "Disease", "f1"),
                    "chemical_p": metric_val(metrics, "Chemical", "precision"),
                    "chemical_r": metric_val(metrics, "Chemical", "recall"),
                    "chemical_f1": metric_val(metrics, "Chemical", "f1"),
                }
            )

        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "scoring",
                    "mode",
                    "max_test",
                    "overall_p",
                    "overall_r",
                    "overall_f1",
                    "disease_p",
                    "disease_r",
                    "disease_f1",
                    "chemical_p",
                    "chemical_r",
                    "chemical_f1",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        print("Ablation summary:")
        print("scoring\tmode\toverall_f1\tdisease_f1\tchemical_f1")
        for row in rows:
            print(
                f"{row['scoring']}\t{row['mode']}\t{row['overall_f1']:.3f}\t{row['disease_f1']:.3f}\t{row['chemical_f1']:.3f}"
            )
        print(f"Ablation CSV: {output_path}")
        return

    metrics = evaluate_samples(
        extractor,
        test_docs,
        show_samples=args.show_samples,
        top_k=retrieval_cfg["top_k"],
        steps_cfg=steps,
        scoring_mode=args.scoring,
    )
    if args.scoring != "set_level":
        print(f"Scoring = {args.scoring}")
    print("Evaluation metrics:")
    print(
        "Overall Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}".format(
            **metrics["overall"]
        )
    )
    print(
        "Disease  Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}".format(
            **metrics["Disease"]
        )
    )
    print(
        "Chemical Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f}".format(
            **metrics["Chemical"]
        )
    )


if __name__ == "__main__":
    main()
