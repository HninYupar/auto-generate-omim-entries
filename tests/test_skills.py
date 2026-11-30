"""The skill library: loading, rendering, and the fingerprint in the config hash."""

from __future__ import annotations

import pytest

from sheldon.core import skills
from sheldon.core.config import Config


def write(root, name, body, desc="what it is for"):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {desc}\n---\n{body}\n", encoding="utf-8")


def test_load_and_render(tmp_path):
    write(tmp_path, "a", "Do A.")
    write(tmp_path, "b", "Do B.")
    got = skills.load(["b", "a"], tmp_path)
    assert [s.name for s in got] == ["b", "a"]          # the order named
    assert got[0].body == "Do B." and got[0].description == "what it is for"
    block = skills.render(got)
    assert block.startswith("**Skills**")
    assert block.index("### Skill: b") < block.index("### Skill: a")
    assert skills.render([]) == ""


def test_names_as_a_string(tmp_path):
    write(tmp_path, "a", "Do A.")
    write(tmp_path, "b", "Do B.")
    assert [s.name for s in skills.load("a, b", tmp_path)] == ["a", "b"]
    assert skills.load(None, tmp_path) == [] and skills.load([], tmp_path) == []


def test_missing_skill_is_an_error(tmp_path):
    write(tmp_path, "a", "Do A.")
    with pytest.raises(FileNotFoundError, match="the library has"):
        skills.load(["nope"], tmp_path)


def test_empty_body_is_an_error(tmp_path):
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / "SKILL.md").write_text("---\nname: e\n---\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no instructions"):
        skills.load(["e"], tmp_path)


def test_editing_a_skill_moves_the_fingerprint(tmp_path):
    write(tmp_path, "a", "Do A.")
    before = skills.fingerprint(["a"], tmp_path)
    write(tmp_path, "a", "Do A, differently.")
    assert skills.fingerprint(["a"], tmp_path) != before
    assert skills.fingerprint([], tmp_path) == ""


def test_config_hash_carries_the_skills(tmp_path):
    write(tmp_path, "a", "Do A.")
    plain = Config(benchmark="omim", method="sheldon", params={})
    with_skill = Config(benchmark="omim", method="sheldon", params={"skills": ["a"], "skills_dir": str(tmp_path)})
    assert plain.config_hash != with_skill.config_hash
    first = with_skill.config_hash
    write(tmp_path, "a", "Do A, differently.")
    assert with_skill.config_hash != first


def test_unknown_mode():
    assert skills.check_mode(None) == "inject"
    with pytest.raises(ValueError):
        skills.check_mode("on_demand")


def test_canary_skill_ships():
    got = skills.load(["test-canary"])
    assert "CANARY-7Q" in got[0].body
