"""Small fake datasets and item files for the soup_eval tests: the `Source` of `tools/draw_items.py` in memory."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

from soup_eval import jury
from soup_eval.schema import FAMILIES

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import draw_items as di  # noqa: E402

REVISIONS = {
    "abisee/cnn_dailymail": "r-cnn",
    "openai/gsm8k": "r-gsm",
    "google-research-datasets/mbpp": "r-mbpp",
    "rajpurkar/squad": "r-squad",
    "fancyzhx/ag_news": "r-ag",
}

TABLES: dict[tuple[str, str | None, str], dict[str, list[Any]]] = {
    ("abisee/cnn_dailymail", "3.0.0", "test"): {
        "article": [f"Article number {i}. It has sentences." for i in range(10)]
    },
    ("openai/gsm8k", "main", "test"): {
        "question": [f"Question {i}?" for i in range(10)],
        "answer": [f"steps\n#### {i * 2},000" for i in range(10)],
    },
    ("google-research-datasets/mbpp", "full", "train"): {
        "task_id": [11, 12, 13],
        "text": ["add", "sub", "mul"],
        "code": ["c1", "c2", "c3"],
        "test_list": [["assert a(1)==1"], ["assert s(1)==1"], ["assert m(1)==1"]],
        "test_setup_code": ["", "S=1", ""],
    },
    ("google-research-datasets/mbpp", "full", "validation"): {
        "task_id": [20, 21],
        "text": ["x20", "x21"],
        "code": ["c", "c"],
        "test_list": [["assert q(1)==1"]] * 2,
        "test_setup_code": ["", ""],
    },
    ("google-research-datasets/mbpp", "full", "test"): {
        "task_id": [30],
        "text": ["x30"],
        "code": ["c"],
        "test_list": [["assert q(1)==1"]],
        "test_setup_code": [""],
    },
    ("google-research-datasets/mbpp", "full", "prompt"): {
        "task_id": [1],
        "text": ["x1"],
        "code": ["c"],
        "test_list": [["assert q(1)==1"]],
        "test_setup_code": [""],
    },
    ("rajpurkar/squad", None, "validation"): {
        "context": [f"Context {i}." for i in range(10)],
        "question": [f"What {i}?" for i in range(10)],
        "answers": [{"text": [f"ans{i}", f"alt{i}"], "answer_start": [0, 1]} for i in range(10)],
    },
    ("fancyzhx/ag_news", None, "test"): {
        "text": [f"News {i}." for i in range(10)],
        "label": [i % 4 for i in range(10)],
    },
}


class FakeSource:
    def revision(self, repo: str) -> str:
        return REVISIONS[repo]

    def load(self, repo: str, config: str | None, split: str, columns: list[str]) -> dict[str, list[Any]]:
        table = TABLES[(repo, config, split)]
        return {c: list(table[c]) for c in columns}

    def shuffled(self, *args: Any) -> list[Any]:
        raise AssertionError("not used")


def spec(family: str) -> Any:
    return next(s for s in di.PLAN if s.name == family)


def file_obj(family: str, role: str, entries: list[dict], **over: Any) -> dict:
    s = spec(family)
    obj = {
        "family": family,
        "role": role,
        "seed": 1,
        "dataset": s.repo,
        "config": s.config,
        "split": "+".join(s.splits),
        "revision": REVISIONS[s.repo],
        "id_convention": "x",
        "text": "x",
        "count": len(entries),
        "ids": [e["id"] for e in entries],
        "items": entries,
    }
    obj.update(over)
    return obj


def sha(*parts: str) -> str:
    return di.text_sha256(" ".join(parts))


def entries_for(family: str) -> list[dict]:
    if family == "summary":
        return [
            {"id": i, "sha256": sha(TABLES[("abisee/cnn_dailymail", "3.0.0", "test")]["article"][i])} for i in (3, 0, 7)
        ]
    if family == "math":
        return [{"id": i, "sha256": sha(f"Question {i}?")} for i in (5, 1)]
    if family == "code":
        return [
            {"id": 12, "sha256": sha("sub"), "position": 1},
            {"id": 30, "sha256": sha("x30"), "position": 5},
            {"id": 11, "sha256": sha("add"), "position": 0},
        ]
    if family == "short_qa":
        return [{"id": 904, "sha256": sha("Context 4.", "What 4?"), "native_row": 4, "passage_sha256": "p"}]
    return [
        {"id": 901, "sha256": sha("News 6."), "native_row": 6},
        {"id": 902, "sha256": sha("News 9."), "native_row": 9},
    ]


def write_items_dir(folder: Path, roles: tuple[str, ...] = ("design",)) -> Path:
    """Item files for every family and the given roles (the same entries in each role), and a manifest."""
    for role in roles:
        for family in FAMILIES:
            (folder / f"{family}.{role}.json").write_text(json.dumps(file_obj(family, role, entries_for(family))))
    manifest = {"datasets": {repo: {"revision": rev} for repo, rev in REVISIONS.items()}}
    (folder / "MANIFEST.json").write_text(json.dumps(manifest))
    return folder


def judge(name: str, vendor: str, price_in: float = 1.0, price_out: float = 4.0) -> dict:
    return {
        "name": name,
        "vendor": vendor,
        "model": f"{vendor}/m-{name}",
        "usd_per_mtok_in": price_in,
        "usd_per_mtok_out": price_out,
    }


YES = '{"supported": "yes", "condensed": "yes", "covers": "yes"}'


class FakePost:
    """A router that answers by rule. Records every call. Thread-safe."""

    def __init__(self, reply: Any = None, usage: tuple[int, int] = (100, 20)) -> None:
        self.reply = reply or (lambda call: (200, YES))
        self.usage = usage
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def __call__(self, url: str, headers: dict, body: bytes, timeout: float) -> jury.HttpResult:
        payload = json.loads(body)
        call = {"url": url, "headers": headers, "payload": payload, "user": payload["messages"][1]["content"]}
        with self._lock:
            self.calls.append(call)
            call["n"] = len(self.calls)
        status, text = self.reply(call)
        if status != 200:
            return jury.HttpResult(status, json.dumps({"error": text}).encode())
        data = {
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": self.usage[0], "completion_tokens": self.usage[1]},
        }
        return jury.HttpResult(200, json.dumps(data).encode())
