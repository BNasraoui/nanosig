"""Paired STEB subset, using the JS and Wasm inside each extension ZIP."""

import argparse
import hashlib
import io
import json
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import pairwise_distances, roc_auc_score

HERE = Path(__file__).resolve().parent
DIST = HERE.parent / "dist"
BASELINE = "52e7562fa4828b26b1d1f7a1a045800993f0ff23fc6bcf6eae99b9cc8a108aa6"


def pan_pairs(data):
    with ZipFile(data / "37159.zip") as outer:
        path = next(p for p in outer.namelist() if "test-corpus2" in p)
        with ZipFile(io.BytesIO(outer.read(path))) as z:
            root = path[:-4] + "/"
            pairs = []
            for line in sorted(read(z, root + "truth.txt").splitlines()):
                if line.startswith("EN"):
                    uid, label = line.split()[:2]
                    prefix = root + uid + "/"
                    known = sorted(
                        p
                        for p in z.namelist()
                        if p.startswith(prefix + "known") and p.endswith(".txt")
                    )
                    assert known
                    pairs.append(
                        (
                            "\n\n".join(read(z, p) for p in known),
                            read(z, prefix + "unknown.txt"),
                            int(label == "Y"),
                        )
                    )
            yield "pan13_en", pairs
    for year, archive in [(24, "10677"), (25, "14891")]:
        with ZipFile(data / f"{archive}.zip") as z:
            for difficulty in ("easy", "medium", "hard"):
                pairs = []
                for path in sorted(z.namelist()):
                    if not path.startswith(
                        f"{difficulty}/validation/problem-"
                    ) or not path.endswith(".txt"):
                        continue
                    key = path.replace("problem-", "truth-problem-")[:-4] + ".json"
                    changes = json.loads(read(z, key))["changes"]
                    lines = [s for s in read(z, path).splitlines() if s.strip()]
                    if len(changes) != len(lines) - 1:
                        continue
                    pairs.extend(
                        (lines[i], lines[i + 1], int(c == 0))
                        for i, c in enumerate(changes)
                    )
                yield f"pan{year}_{difficulty}", pairs


def read(z, name):
    return (
        z.read(name).decode(errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    )


def embed(engines, groups, clean=False):
    payload = "".join(json.dumps(g, ensure_ascii=False) + "\n" for g in groups).encode()
    for name, path in engines.items():
        cmd = ["node", HERE / "embed.mjs", path, name]
        if clean:
            cmd.append("--clean")
        raw = subprocess.run(
            cmd, check=True, input=payload, stdout=subprocess.PIPE
        ).stdout
        x = np.frombuffer(raw, dtype=np.float64).reshape(
            len(groups), 2 if clean else 1, 256
        )
        assert np.isfinite(x).all()
        np.testing.assert_allclose(np.linalg.norm(x, axis=2), 1, atol=1e-5)
        if name == "baseline":
            reference = x
        if name == "rust":
            np.testing.assert_array_equal(x, reference)
        assert np.max(np.abs(x - reference)) < 1e-5
        yield name, x, reference


def pairs_job(engines, pairs):
    texts = list(dict.fromkeys(t for a, b, _ in pairs for t in (a, b)))
    ids = {t: i for i, t in enumerate(texts)}
    left, right, labels = np.array([(ids[a], ids[b], y) for a, b, y in pairs]).T
    out = {}
    for name, x, reference in embed(engines, [[t] for t in texts]):
        v = x[:, 0].astype(np.float32)
        scores = np.einsum("ij,ij->i", v[left], v[right])
        if name == "baseline":
            baseline = scores
        out[name] = {
            "pairs": len(pairs),
            "auc": float(roc_auc_score(labels, scores)),
            "max_vector_delta": float(np.max(np.abs(x - reference))),
            "max_score_delta": float(np.max(np.abs(scores - baseline))),
        }
    return out


def retrieval_job(engines, raw, dataset):
    grouped = defaultdict(list)
    with (raw / f"{dataset}_retrieval" / f"{dataset}_retrieval.jsonl").open() as f:
        for row in map(json.loads, f):
            grouped[row["is_query"], row["label"]].append(row["text"])
    keys = sorted(k for q, k in grouped if q)
    assert len(keys) == 500 and set(keys) == {k for q, k in grouped if not q}
    groups = [grouped[q, k] for q in (True, False) for k in keys]
    out, original = {}, {}
    for name, x, reference in embed(engines, groups, clean=True):
        for i, mode in enumerate(["raw", "prepared"]):
            if mode == "raw":
                # STEB RetrievalTask: L2-normalize, then rank cosine distances.
                v = x[:, i].astype(np.float32)
                v /= np.linalg.norm(v, axis=1, keepdims=True)
                order = np.argsort(
                    pairwise_distances(v[:500], v[500:], metric="cosine"), axis=1
                )
            else:
                v = x[:, i]
                order = np.argsort(-(v[:500] @ v[500:].T), axis=1, kind="stable")
            ranks = np.where(order == np.arange(500)[:, None])[1] + 1
            if name == "baseline":
                original[mode] = order, ranks
            base, correct = original[mode]
            out.setdefault(mode, {})[name] = {
                "recall1": float(np.mean(ranks == 1)),
                "recall8": float(np.mean(ranks <= 8)),
                "mrr": float(np.mean(1 / ranks)),
                "winners_changed": int(sum(order[:, 0] != base[:, 0])),
                "true_ranks_changed": int(sum(ranks != correct)),
                "lists_changed": int(np.any(order != base, axis=1).sum()),
                "max_vector_delta": float(np.max(np.abs(x[:, i] - reference[:, i]))),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("raw_datasets", type=Path)
    parser.add_argument("pan_archives", type=Path)
    args = parser.parse_args()
    assert hashlib.sha256(args.baseline.read_bytes()).hexdigest() == BASELINE
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        engines = {}
        for name, path in [
            ("baseline", args.baseline),
            ("rust", DIST / "nanosig-chrome.zip"),
            ("blood", DIST / "nanosig-chrome-blood.zip"),
        ]:
            folder = Path(tmp) / name
            with ZipFile(path) as z:
                z.extractall(folder)
            (folder / "package.json").write_text('{"type":"module"}')
            engines[name] = folder
        jobs = {
            d: pool.submit(retrieval_job, engines, args.raw_datasets, d)
            for d in ("stackexchange", "fanfiction", "amazon")
        }
        for label, pairs in pan_pairs(args.pan_archives):
            print(json.dumps({label: pairs_job(engines, pairs)}), flush=True)
        for label, job in jobs.items():
            print(json.dumps({label: job.result()}), flush=True)


if __name__ == "__main__":
    main()
