import sys
from pathlib import Path


script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
sys.path.insert(0, str(project_root))


def main():
    try:
        from src.app import load_docs, run_extraction_result, run_batch_eval
    except Exception as exc:
        print(f"Failed to import app modules: {exc}")
        print(f"sys.path[0]={sys.path[0]}")
        return 1

    try:
        docs = load_docs()
        test_docs = docs.get("test", [])
        if not test_docs:
            print("No test docs available.")
            return 1
        sample = test_docs[0]
        text = sample.get("text", "")
        gold_entities = sample.get("entities", [])
        gold_relations = sample.get("relations", [])

        result = run_extraction_result(
            text,
            gold_entities,
            gold_relations=gold_relations,
            top_k=3,
            max_candidates=50,
            scoring="set_level",
            history=[],
        )
        required_keys = [
            "pred_entities",
            "pred_relations",
            "relation_metrics_text",
            "relation_metrics_mesh",
        ]
        missing = [key for key in required_keys if key not in result]
        if missing:
            print("Missing keys in run_extraction_result:", missing)
            return 1

        report = run_batch_eval(max_test=2)
        required_report_keys = [
            "results_jsonl_path",
            "error_cases_path",
            "metadata",
        ]
        missing_report = [key for key in required_report_keys if key not in report]
        if missing_report:
            print("Missing keys in run_batch_eval report:", missing_report)
            return 1
    except Exception as exc:
        print(f"Smoke test failed: {exc}")
        print(f"sys.path[0]={sys.path[0]}")
        return 1

    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
