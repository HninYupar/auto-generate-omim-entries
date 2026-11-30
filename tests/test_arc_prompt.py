"""ARC's task text: ARC Prize's own harness prompt by default, the earlier
rendering under `benchmark_opts.prompt: rows`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sheldon.benchmarks.arc_agi import ARC_PRIZE_FORMAT, ARC_PRIZE_PROMPT, ArcAgi2, parse_grid

TASK = {
    "train": [
        {"input": [[1, 0], [0, 0]], "output": [[0, 1], [0, 0]]},
        {"input": [[0, 0], [2, 0]], "output": [[0, 0], [0, 2]]},
    ],
    "test": [{"input": [[3, 0], [0, 0]], "output": [[0, 3], [0, 0]]}],
}


def _bench(tmp_path: Path, **opts) -> ArcAgi2:
    d = tmp_path / "arc-agi-2" / "evaluation"
    d.mkdir(parents=True)
    (d / "abcd1234.json").write_text(json.dumps(TASK))
    return ArcAgi2(root=tmp_path / "arc-agi-2", **opts)


def test_the_default_is_arc_prizes_prompt(tmp_path):
    bench = _bench(tmp_path)
    (task,) = bench.load("eval")
    examples = (
        "--Example 0-- \n\n INPUT: \n\n[[1, 0], [0, 0]]\n\nOUTPUT: \n\n[[0, 1], [0, 0]]\n\n"
        "--Example 1-- \n\n INPUT: \n\n[[0, 0], [2, 0]]\n\nOUTPUT: \n\n[[0, 0], [0, 2]]\n\n"
    )
    assert task.question == ARC_PRIZE_PROMPT.format(
        training_examples=examples, test_input="[[3, 0], [0, 0]]"
    )
    assert task.question.startswith("You are participating in a puzzle solving competition.")
    assert task.question.endswith("--End of Test Input--\n\nYour response:")
    assert bench.answer_format == ARC_PRIZE_FORMAT
    assert "[[0, 3], [0, 0]]" not in task.question  # the test output stays out
    assert parse_grid("[[0, 3], [0, 0]]") == [[0, 3], [0, 0]]  # an answer in its format parses


def test_rows_keeps_the_earlier_rendering(tmp_path):
    bench = _bench(tmp_path, prompt="rows")
    (task,) = bench.load("eval")
    assert task.question.startswith(
        "You are given input/output grid pairs that all follow one hidden rule."
    )
    assert "## Example 1\nInput:\n10\n00\nOutput:\n01\n00" in task.question
    assert "transform(grid) -> grid" in bench.answer_format


def test_an_unknown_prompt_is_refused(tmp_path):
    with pytest.raises(ValueError, match="benchmark_opts.prompt"):
        _bench(tmp_path, prompt="official")
