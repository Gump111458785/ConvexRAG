"""Prepare a fixed train/validation/holdout split from official data files."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path, PurePosixPath
import tempfile
from zipfile import ZipFile

SIZES = {"train": 1000, "validation": 300, "holdout": 500}
FILENAMES = {
    "2wiki": {"train": "train.json", "dev": "dev.json"},
    "musique": {
        "train": "musique_ans_v1.0_train.jsonl",
        "dev": "musique_ans_v1.0_dev.jsonl",
    },
}
WIKI_REVISION = "612bc5039a457880d9e7d84c3b0a4cf154b70e4f"
WIKI_PARQUET_SHA256 = {
    "train": "a0f464f1604edf40ad990b605c61c03d56911c106d09ad32becf6afcf3201d52",
    "dev": "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d",
}


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    query: str
    passages: tuple[Passage, ...]
    gold: tuple[str, ...]
    kind: str

    def __post_init__(self):
        ids = {doc.id for doc in self.passages}
        if not self.query.strip():
            raise ValueError("empty query")
        if not ids or len(ids) != len(self.passages):
            raise ValueError("empty pool or duplicate passage IDs")
        if not self.gold or not set(self.gold) <= ids:
            raise ValueError("missing or unresolved evidence")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_bytes(path, contents):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(contents)
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_bytes(path, (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest_order(seed, *values):
    return hashlib.sha256(json.dumps([seed, *values], ensure_ascii=False).encode()).digest()


def read_release(source, dataset, split):
    name = FILENAMES[dataset][split]
    if source.is_dir():
        parquet = source / f"{split}.parquet"
        if dataset == "2wiki" and parquet.exists():
            import pyarrow.parquet as pq

            digest = sha256(parquet)
            if digest != WIKI_PARQUET_SHA256[split]:
                raise ValueError(f"2Wiki Parquet SHA256 differs from the authors' release: {parquet}")
            columns = ["_id", "type", "question", "context", "supporting_facts"]
            batches = pq.ParquetFile(parquet).iter_batches(batch_size=1024, columns=columns)
            rows = (row for batch in batches for row in batch.to_pylist())
            return rows, {"member": parquet.name, "sha256": digest, "revision": WIKI_REVISION}
        files = sorted(path for path in source.rglob(name) if "__MACOSX" not in path.parts)
        if len(files) != 1:
            raise ValueError(f"expected one {name} below {source}, found {len(files)}")
        raw = files[0].read_bytes()
        member = str(files[0].relative_to(source))
    else:
        with ZipFile(source) as archive:
            files = [
                path for path in archive.namelist()
                if PurePosixPath(path).name == name and "__MACOSX" not in PurePosixPath(path).parts
            ]
            if len(files) != 1:
                raise ValueError(f"expected one {name} in {source}, found {len(files)}")
            member = files[0]
            raw = archive.read(member)
    digest = hashlib.sha256(raw).hexdigest()
    if name.endswith(".jsonl"):
        rows = (json.loads(line) for line in raw.splitlines() if line.strip())
    else:
        rows = iter(json.loads(raw))
    return rows, {"member": member, "sha256": digest}


def wiki_question(row):
    context = row["context"]
    supporting_facts = row["supporting_facts"]
    if isinstance(context, str):
        context = json.loads(context)
    if isinstance(supporting_facts, str):
        supporting_facts = json.loads(supporting_facts)
    passages = tuple(
        Passage(str(index), title, " ".join(sentences).strip())
        for index, (title, sentences) in enumerate(context)
    )
    titles = Counter(doc.title for doc in passages)
    indices = {doc.title: index for index, doc in enumerate(passages)}
    gold = set()
    for title, sentence_index in supporting_facts:
        if titles[title] == 0:
            raise ValueError("evidence title missing")
        if titles[title] > 1:
            raise ValueError("evidence title ambiguous")
        index = indices[title]
        if type(sentence_index) is not int or not 0 <= sentence_index < len(context[index][1]):
            raise ValueError("invalid evidence sentence index")
        gold.add(str(index))
    return Question(row["_id"], row["question"], passages, tuple(sorted(gold)), row.get("type", ""))


def musique_question(row):
    passages = tuple(
        Passage(str(doc["idx"]), doc["title"], doc["paragraph_text"])
        for doc in row["paragraphs"]
    )
    gold = tuple(str(doc["idx"]) for doc in row["paragraphs"] if doc["is_supporting"])
    return Question(row["id"], row["question"], passages, gold, row["id"].split("_", 1)[0])


def eligible(rows, dataset, seed, split, maximum):
    parse = wiki_question if dataset == "2wiki" else musique_question
    source_key = "_id" if dataset == "2wiki" else "id"
    questions = []
    stats = Counter()
    seen = set()
    for row in rows:
        stats["raw"] += 1
        qid = row[source_key]
        if not isinstance(qid, str) or not qid or qid in seen:
            raise ValueError(f"invalid or repeated source question ID in {split}: {qid!r}")
        seen.add(qid)
        if not row["context" if dataset == "2wiki" else "paragraphs"]:
            stats["excluded_empty_pool"] += 1
            continue
        try:
            question = parse(row)
        except ValueError as error:
            stats[f"excluded_{error}"] += 1
            continue
        priority = int.from_bytes(digest_order(seed, dataset, split, question.id), "big")
        entry = (-priority, question.id, question)
        if len(questions) < maximum:
            heapq.heappush(questions, entry)
        elif entry > questions[0]:
            heapq.heapreplace(questions, entry)
        stats["eligible"] += 1
        stats["with_duplicate_titles"] += len({doc.title for doc in question.passages}) < len(
            question.passages
        )
        stats["with_blank_passage_body"] += any(not doc.text.strip() for doc in question.passages)
        stats[f"eligible_evidence_{len(question.gold)}"] += 1
    return [entry[2] for entry in sorted(questions, reverse=True)], dict(stats), seen


def serialize(question, split, seed):
    # A label-independent secondary ranking key avoids rewarding source paragraph order on ties.
    passages = sorted(
        question.passages, key=lambda doc: digest_order(seed, question.id, doc.id)
    )
    return {
        "id": question.id,
        "query": question.query,
        "split": split,
        "kind": question.kind,
        "gold": question.gold,
        "passages": [vars(doc) for doc in passages],
    }


def prepare(source, dataset, out, seed, source_url, source_version):
    parts = {}
    sources = {}
    statistics = {}
    ids = {}
    train_size = SIZES["train"]
    val_size = SIZES["validation"]
    holdout_size = SIZES["holdout"]
    totals = {"train": train_size + val_size, "dev": holdout_size}
    for split in ("train", "dev"):
        rows, sources[split] = read_release(source, dataset, split)
        parts[split], statistics[split], ids[split] = eligible(
            rows, dataset, seed, split, totals[split]
        )
    if ids["train"] & ids["dev"]:
        raise ValueError("official training and development IDs overlap")
    if len(parts["train"]) < train_size + val_size or len(parts["dev"]) < holdout_size:
        raise ValueError(f"insufficient eligible records for {SIZES}")
    splits = {
        "train": parts["train"][:train_size],
        "validation": parts["train"][train_size:train_size + val_size],
        "holdout": parts["dev"][:holdout_size],
    }
    rows = [serialize(q, split, seed) for split, questions in splits.items() for q in questions]
    selected = out / "selected.jsonl"
    atomic_bytes(selected, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())
    manifest = {
        "dataset": dataset,
        "release": source_version,
        "source_url": source_url,
        "archive_sha256": sha256(source) if source.is_file() else None,
        "source_files": sources,
        "seed": seed,
        "sampling": "ascending SHA256(seed,dataset,source_split,id), computed before scoring",
        "candidate_order": "ascending SHA256(seed,question_id,passage_id); used for exact score ties",
        "official_split": {"train": "train", "validation": "train", "holdout": "dev"},
        "source_statistics": statistics,
        "sample_statistics": {
            split: {
                "questions": len(questions),
                "passages": sum(len(q.passages) for q in questions),
                "gold_count_histogram": dict(Counter(len(q.gold) for q in questions)),
                "type_histogram": dict(Counter(q.kind for q in questions)),
                "no_valid_pair": sum(len(q.gold) == len(q.passages) for q in questions),
            }
            for split, questions in splits.items()
        },
        "splits": {split: [q.id for q in questions] for split, questions in splits.items()},
        "selected_sha256": sha256(selected),
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=FILENAMES, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Official data ZIP or extracted tree.")
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--source-version", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    manifest = prepare(args.source, args.dataset, args.out, args.seed, args.source_url, args.source_version)
    print(json.dumps(manifest["sample_statistics"], indent=2))


if __name__ == "__main__":
    main()
