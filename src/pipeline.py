"""Train and evaluate a Titanic model in separate DVC stages."""

import argparse
import json
import pickle
from pathlib import Path

import pandas as pd
import yaml

from src.prepare import PREPARED_PATH
from src.train import build_model, evaluate, split_data

OUTPUT_DIR = Path("artifacts/hw-4")
MODEL_PATH = OUTPUT_DIR / "model.pkl"
METRICS_PATH = OUTPUT_DIR / "metrics.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = split_data(pd.read_csv(PREPARED_PATH))
    if args.stage == "train":
        params = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
        c = params["model"]["C"]
        model = build_model(c)
        model.fit(x_train, y_train)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with MODEL_PATH.open("wb") as file:
            pickle.dump(model, file)
        print(f"Trained on {len(x_train)} rows with C={c}. Saved {MODEL_PATH}")
    else:
        with MODEL_PATH.open("rb") as file:
            model = pickle.load(file)
        metrics = {
            **evaluate(model, x_test, y_test),
            "train_rows": len(x_train),
            "test_rows": len(x_test),
        }
        result = json.dumps(metrics, indent=2, allow_nan=False)
        METRICS_PATH.write_text(result + "\n", encoding="utf-8")
        print(result)


if __name__ == "__main__":
    main()
