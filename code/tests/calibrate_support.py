"""Fakes of the calibration tests: a tokenizer, a dataset source and an item file for a draw of 9 prompts."""

import json
import sys
import zlib
from pathlib import Path

DRAW = 1
REVISION = {"code": "rev-code", "math": "rev-math", "general": "rev-general"}
REPOS = {
    "code": "theblackcat102/evol-codealpaca-v1",
    "math": "openai/gsm8k",
    "general": "databricks/databricks-dolly-15k",
}


class FakeTokenizer:
    """Word-level ids 2..61; the chat template renders `<u> text <a>`; id 1 is the end-of-sequence token."""

    eos_token_id = 1

    def apply_chat_template(self, messages, add_generation_prompt, enable_thinking, tokenize):
        assert add_generation_prompt is True and enable_thinking is False and tokenize is False
        return "<u> " + messages[0]["content"] + " <a>"

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return [2 + zlib.crc32(w.encode()) % 60 for w in text.split()]

    def decode(self, ids):
        return " ".join(f"t{i}" for i in ids)


def tables() -> dict[str, dict[str, list]]:
    return {
        "code": {"instruction": [f"write function number {i} that sorts a list" for i in range(12)]},
        "math": {"question": [f"a shop sells {i} apples and then {i + 3} more how many" for i in range(12)]},
        "general": {
            "instruction": [f"tell me about topic {i} in your own words" for i in range(14)],
            "context": ["" if i % 7 else "some context" for i in range(14)],  # rows 0 and 7 have context
            "category": ["open_qa" if i % 2 else "brainstorming" for i in range(14)],
        },
    }


class FakeSource:
    def __init__(self, data: dict[str, dict[str, list]] | None = None, revisions: dict[str, str] | None = None):
        self.data = data or tables()
        self.revisions = revisions or {REPOS[k]: REVISION[k] for k in REPOS}

    def revision(self, repo: str) -> str:
        return self.revisions[repo]

    def load(self, repo, config, split, columns):
        name = next(k for k, v in REPOS.items() if v == repo)
        return {c: list(self.data[name][c]) for c in columns}

    def shuffled(self, repo, config, split, column):
        raise AssertionError("calibration items are not shuffled")


IDS = {"code": [5, 0, 9], "math": [11, 2, 7], "general": [3, 0, 8]}  # general ids are positions after the filter


def item_file(path: Path, *, draw: int = DRAW, edit=None) -> Path:
    """`items/calibration.D<draw>.json` for the fake tables, in the layout of `draw_items.draw_calibration`."""

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import draw_items as di

    data = tables()
    context_free = [r for r, c in enumerate(data["general"]["context"]) if c == ""]
    blocks = []
    for spec in di.CALIBRATION:
        items = []
        for item_id in IDS[spec.name]:
            row = context_free[item_id] if spec.name == "general" else item_id
            item = {"id": item_id, "sha256": di.text_sha256(data[spec.name][spec.text_column][row])}
            if spec.name == "general":
                item["row"] = row
            items.append(item)
        block = {
            "name": spec.name,
            "dataset": spec.repo,
            "config": spec.config,
            "split": spec.split,
            "revision": REVISION[spec.name],
            "count": len(items),
            "ids": [i["id"] for i in items],
            "items": items,
        }
        if spec.name == "general":
            block["filter"] = "context == ''"
            block["category_counts"] = {"brainstorming": 2, "open_qa": 1}
        blocks.append(block)
    content = {"role": "calibration", "draw": draw, "seed": 20261119, "count": 9, "sources": blocks}
    if edit is not None:
        edit(content)
    path.mkdir(parents=True, exist_ok=True)
    out = path / f"calibration.D{draw}.json"
    out.write_text(json.dumps(content, indent=2))
    return path


def run_tiny_calibration(full_dir: Path, out_dir: Path, *, max_new_tokens: int = 6, probe_size: int = 16) -> Path:
    """One draw of 9 prompts of random token ids through the tiny 4-bit model, with the real calibration runner."""
    import random

    from expert_soup.calibrate import CalibrationSettings, calibrate_draw
    from expert_soup.mlx_side import load_folder
    from expert_soup.mlx_taps import CalibrationPrompt

    rng = random.Random(0)
    prompts = [
        CalibrationPrompt(source, i, tuple(rng.randrange(2, 60) for _ in range(8)))
        for source in ("code", "math", "general")
        for i in range(3)
    ]
    loaded = load_folder(full_dir)
    calibrate_draw(
        loaded.model,
        prompts,
        CalibrationSettings(DRAW, max_new_tokens, probe_size=probe_size),
        out_dir,
        eos_ids={1},
        decode=FakeTokenizer().decode,
        identity={"model": "tiny"},
    )
    return out_dir
