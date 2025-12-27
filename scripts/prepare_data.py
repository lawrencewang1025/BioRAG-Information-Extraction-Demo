import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.data import load_bio_dataset, resolve_processed_dir
from src.utils import load_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()

    config = load_yaml(args.config)
    dataset_cfg = config["dataset"]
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
    for split, items in docs.items():
        print(f"{split}: {len(items)} docs")

    processed_path = Path(processed_dir)
    print(f"Processed data saved to {processed_path.resolve()}")


if __name__ == "__main__":
    main()
