"""Score every candidate with frozen local BM25 and a verified offline BGE snapshot."""

import argparse
from collections import Counter
import importlib.metadata as metadata
from io import BytesIO
import json
import os
from pathlib import Path
import re
import resource
from time import perf_counter

import numpy as np

from .data import atomic_bytes, read_json, sha256, write_json

MODEL = "BAAI/bge-base-en-v1.5"
REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
WEIGHT_SHA256 = "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7"
MODEL_FILES = (
    "config.json", "model.safetensors", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.txt",
)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
K1, B = 1.2, 0.75
EPSILON = 1e-8
BLOCK = 100
WORD = re.compile(r"[^\W_]+", flags=re.UNICODE)


def bm25(query, passages):
    documents = [Counter(WORD.findall(text.casefold())) for text in passages]
    lengths = np.array([sum(doc.values()) for doc in documents], dtype=float)
    scores = np.zeros(len(documents))
    if not lengths.mean():
        return scores
    length_factor = K1 * (1 - B + B * lengths / lengths.mean())
    for term in sorted(set(WORD.findall(query.casefold()))):
        frequencies = np.array([doc[term] for doc in documents], dtype=float)
        df = np.count_nonzero(frequencies)
        idf = np.log1p((len(documents) - df + 0.5) / (df + 0.5))
        scores += idf * (K1 + 1) * frequencies / (frequencies + length_factor)
    return scores


def normalize(scores):
    minimum = scores.min(axis=0)
    spread = scores.max(axis=0) - minimum
    return np.divide(
        scores - minimum, spread, out=np.zeros_like(scores), where=spread >= EPSILON
    )


def passage_text(doc):
    return "\n".join(part for part in (doc["title"], doc["text"]) if part)


def save_npz(path, **arrays):
    output = BytesIO()
    np.savez_compressed(output, **arrays)
    atomic_bytes(path, output.getvalue())


def verify_selection(selection):
    manifest = read_json(selection / "manifest.json")
    if sha256(selection / "selected.jsonl") != manifest["selected_sha256"]:
        raise ValueError("selected.jsonl does not match the manifest")
    with (selection / "selected.jsonl").open(encoding="utf-8") as handle:
        questions = [json.loads(line) for line in handle]
    pairs = [(row["split"], row["id"]) for row in questions]
    expected = [(split, qid) for split, ids in manifest["splits"].items() for qid in ids]
    if pairs != expected:
        raise ValueError("selected question IDs do not match the split manifest order")
    return questions, manifest


class Encoder:
    def __init__(self, model, device, batch_size, max_length, threads):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            model, local_files_only=True, use_safetensors=True
        ).to(device).eval()

    def encode(self, texts):
        position = {text: index for index, text in enumerate(dict.fromkeys(texts))}
        unique = list(position)
        indices = sorted(range(len(unique)), key=lambda index: len(unique[index]))
        embeddings = np.empty((len(unique), self.model.config.hidden_size), dtype=np.float32)
        with self.torch.inference_mode():
            for start in range(0, len(unique), self.batch_size):
                batch = indices[start:start + self.batch_size]
                encoded = self.tokenizer(
                    [unique[index] for index in batch], padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**encoded).last_hidden_state[:, 0]
                embeddings[batch] = self.torch.nn.functional.normalize(
                    hidden.float(), p=2, dim=1
                ).cpu().numpy()
        return embeddings[[position[text] for text in texts]]


def scores_for_chunk(chunk, encoder):
    texts = [[passage_text(doc) for doc in row["passages"]] for row in chunk]
    queries = [row["query"] for row in chunk]
    offsets = np.cumsum([0] + [len(documents) for documents in texts])
    start = perf_counter()
    sparse = [bm25(query, documents) for query, documents in zip(queries, texts)]
    bm25_seconds = perf_counter() - start
    start = perf_counter()
    embeddings = encoder.encode(
        [QUERY_PREFIX + query for query in queries] + [doc for docs in texts for doc in docs]
    )
    query_vectors, passage_vectors = embeddings[:len(chunk)], embeddings[len(chunk):]
    raw = [
        np.column_stack((
            sparse[index],
            np.sum(passage_vectors[left:right] * query_vectors[index], axis=1),
        ))
        for index, (left, right) in enumerate(zip(offsets[:-1], offsets[1:]))
    ]
    dense_seconds = perf_counter() - start
    if not all(np.isfinite(scores).all() for scores in raw):
        raise ValueError("non-finite raw retrieval scores")
    return np.concatenate(raw), bm25_seconds, dense_seconds


def score(selection, model, out, batch_size, max_length, threads, device, pilot):
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA selected but CUDA is unavailable")
    questions, manifest = verify_selection(selection)
    model_hashes = {name: sha256(model / name) for name in MODEL_FILES}
    if model_hashes["model.safetensors"] != WEIGHT_SHA256:
        raise ValueError("model weights do not match the BAAI release SHA256")
    config = {
        "cache_format": 1,
        "selected_sha256": manifest["selected_sha256"],
        "dataset": manifest["dataset"],
        "model": MODEL,
        "revision": REVISION,
        "model_file_sha256": model_hashes,
        "query_prefix": QUERY_PREFIX,
        "pooling": "CLS, L2-normalize then cosine",
        "passage_text": "title + newline + body",
        "max_length": max_length,
        "batch_size": batch_size,
        "threads": threads,
        "device": device,
        "packages": {name: metadata.version(name) for name in ("torch", "transformers", "numpy")},
        "bm25": {
            "k1": K1, "b": B, "idf": "log1p((D-df+0.5)/(df+0.5)) per candidate pool",
            "tokenizer": WORD.pattern, "casing": "casefold", "query_terms": "unique",
        },
        "minmax_epsilon": EPSILON,
    }
    chunks = out / "score_chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    config_path = chunks / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError(f"scoring configuration changed; use a fresh output directory: {out}")
    write_json(config_path, config)
    selected = questions[:BLOCK] if pilot else questions
    raw = []
    timings = []
    encoder = None
    for first in range(0, len(selected), BLOCK):
        chunk = selected[first:first + BLOCK]
        end = first + len(chunk)
        path = chunks / f"{first:04d}-{end:04d}.npz"
        if not path.exists():
            if encoder is None:
                load_start = perf_counter()
                encoder = Encoder(model, device, batch_size, max_length, threads)
                print(f"Loaded {MODEL} on {device} in {perf_counter() - load_start:.2f}s", flush=True)
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            values, sparse_seconds, dense_seconds = scores_for_chunk(chunk, encoder)
            memory = {
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "peak_cuda_allocated_mib": (
                    torch.cuda.max_memory_allocated(device) / 1024**2
                    if torch.device(device).type == "cuda" else None
                ),
            }
            timing = {
                "questions": len(chunk), "passages": len(values),
                "bm25_seconds": sparse_seconds, "dense_seconds": dense_seconds, **memory,
            }
            save_npz(path, raw=values, timing=json.dumps(timing))
        with np.load(path, allow_pickle=False) as cache:
            values = cache["raw"]
            timing = json.loads(cache["timing"].item())
        raw.append(values)
        timings.append(timing)
        print(f"{end}/{len(selected)} questions: {json.dumps(timing)}", flush=True)
        if first == 0:
            projected_seconds = len(questions) / len(chunk) * (
                timing["bm25_seconds"] + timing["dense_seconds"]
            )
            write_json(out / "pilot.json", {
                **timing, "question_ids": [row["id"] for row in chunk],
                "estimated_full_scoring_seconds": projected_seconds,
                "device": device, "model": MODEL, "revision": REVISION,
            })
    counts = [len(row["passages"]) for row in selected]
    offsets = np.cumsum([0] + counts)
    raw = np.concatenate(raw)
    if len(raw) != offsets[-1]:
        raise ValueError("cache candidate count does not match selected data")
    normalized = np.concatenate([normalize(raw[a:b]) for a, b in zip(offsets[:-1], offsets[1:])])
    config["timings"] = timings
    config["pilot_only"] = pilot
    path = out / ("pilot_scores.npz" if pilot else "scores.npz")
    save_npz(
        path, raw=raw, normalized=normalized, offsets=offsets, metadata=json.dumps(config),
        question_ids=np.array([row["id"] for row in selected]),
        splits=np.array([row["split"] for row in selected]),
        passage_ids=np.array([doc["id"] for row in selected for doc in row["passages"]]),
        gold=np.array([
            doc["id"] in row["gold"] for row in selected for doc in row["passages"]
        ], dtype=bool),
    )
    print(f"Wrote {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256, choices=(256, 512))
    parser.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
    parser.add_argument("--pilot", action="store_true", help="Score the first 100 train questions.")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch size and thread count must be at least 1")
    score(
        args.selection, args.model, args.out, args.batch_size, args.max_length,
        args.threads, args.device, args.pilot,
    )


if __name__ == "__main__":
    main()
