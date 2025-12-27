import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.data import load_bio_dataset, resolve_processed_dir
from src.rag import RagExtractor, save_index
from src.utils import load_yaml, resolve_index_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--index-path", default=None)
    args = parser.parse_args()

    config = load_yaml(args.config)
    dataset_cfg = config["dataset"]
    retrieval_cfg = config["retrieval"]
    extraction_cfg = config["extraction"]

    processed_dir = resolve_processed_dir(args.processed_dir, dataset_cfg["name"])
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

    index_path = (
        Path(args.index_path)
        if args.index_path
        else resolve_index_path("artifacts", dataset_cfg["name"])
    )
    index_path.parent.mkdir(parents=True, exist_ok=True)
    save_index(index_path, extractor)
    print(f"Saved index to {index_path.resolve()}")


if __name__ == "__main__":
    main()
