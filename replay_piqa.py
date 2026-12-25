"""Check the labeled PIQA split against archived answer selections.

Run with Python 3.12 and Lighteval from huggingface/lighteval#1632
(bd4ce4b83a40d2a79944e5a8f35100b82028b8fe). Tested with datasets 5.2.0
and pyarrow 26.0.1. Use a new directory for the four public Parquet files.

    python replay_piqa.py --download
    HF_HUB_OFFLINE=1 python replay_piqa.py

The AIM-Harvard runs used a different prompt with numbered options.
We map each saved choice back to A/B by exact answer text and replay only
that decision. The archives contain no predictions for hidden test rows.
"""

import argparse
import hashlib
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

SPLIT = "142c51238b3ca2bc61e9a075913871b8b600e8e1"
RUNS = {
    "2b": (
        "74cbe9f3f21409fddc3a9cfbb66ae9c2ce2ac973",
        "50bdc601fbed0cd46d151efb2c254653de40b492fa5ca5499e9f56db2ccd9d9e",
    ),
    "9b": (
        "6652a20ba05c899e086c775c30656fefa35b23c4",
        "010e3c521d7aefc06a9e28b3d9960c247fdde037ccfbd7850ecd52b5bfe7116c",
    ),
    "9b_it": (
        "6853d61ac6209b1888b624dc835b42a5cc86aee4",
        "aac78bd0d0c1548a68fdc19539a38d300e8a94847d9e85c7e98b73decf81bfbb",
    ),
}


def load(repo, revision, name, sha, download):
    path = Path(repo.split("/")[-1] + ".parquet")
    if download and not path.exists():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
        subprocess.run(["curl", "-fsSL", url, "-o", str(path)], check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return pq.read_table(path).to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch inputs only, requires curl")
    download = parser.parse_args().download
    if not __debug__:
        parser.error("Use standard Python with assertions enabled")
    rows = load(
        "ybisk/piqa",
        SPLIT,
        "plain_text/validation/0000.parquet",
        "40e1677bba609c8801deacc171d76f3e24c083f365c95a1cbda7520c923dfea2",
        download,
    )
    runs = {
        model: load(
            f"AIM-Harvard/google_gemma_2_{model}_piqa",
            revision,
            "data/train-00000-of-00001.parquet",
            sha,
            download,
        )
        for model, (revision, sha) in RUNS.items()
    }
    if download:
        print("Verified four public files")
        return

    from lighteval.models.model_output import ModelResponse
    from lighteval.tasks.lighteval_task import LightevalTask
    from lighteval.tasks.tasks.piqa import piqa

    task = LightevalTask(piqa)
    assert task.evaluation_split == ["validation"] and piqa.hf_revision == SPLIT
    task.dataset = {"validation": rows}
    docs = task.eval_docs()
    assert len(rows) == len(docs) == 1838
    for model, records in runs.items():
        scores = []
        for i, (row, record, doc) in enumerate(zip(rows, records, docs, strict=True), 1):
            options = [row["sol1"], row["sol2"]]
            assert row["label"] in (0, 1) and options[0] != options[1]
            assert record["id"] == i
            assert record["input_prompt"] == (
                f"Question: {row['goal']}\n\nOptions:\n1. {options[0]}\n2. {options[1]}\n\nAnswer:"
            )
            assert record["correct_answer"] == options[row["label"]]
            assert doc.choices == ["A", "B"]
            assert doc.get_golds() == ["AB"[row["label"]]]
            selection = "AB"[options.index(record["best_choice"])]
            response = ModelResponse(text=[selection])
            score = task.metrics[0].compute_sample(doc=doc, model_response=response)["em"]
            assert record["model_score"] in ("Correct", "Incorrect")
            assert score == (record["model_score"] == "Correct")
            scores.append(score)
        print(model, sum(scores), "/", len(scores), f"{task.aggregation()['em'](scores):.4%}")


if __name__ == "__main__":
    main()
