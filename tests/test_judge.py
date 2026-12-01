"""The OMIM judge: what it judges, what it is shown, what it writes. Offline throughout."""

from __future__ import annotations

import json
import re

import pytest

from sheldon import judge
from sheldon.core.llm import FakeLLM

MIM = "621692"
GOLD = ["111", "222"]
FINAL = ["111", "444"]  # 444 was never returned by a tool call


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


@pytest.fixture
def run(tmp_path, monkeypatch):
    data = tmp_path / "data"
    _write(
        data / "omim" / "evaluation" / f"{MIM}.json",
        {
            "train": [],
            "test": [
                {
                    "input": {"disease": "TEST DISEASE 42B", "symbol": "TD42B",
                              "phenotype_mim_number": MIM, "gene": "GENEX"},
                    "output": [{"pmid": p, "title": f"gold {p}"} for p in GOLD],
                }
            ],
            "meta": {},
        },
    )
    monkeypatch.setenv("SHELDON_DATA", str(data))

    r = tmp_path / "run"
    _write(r / "config.json", {"config": {"split": "eval"}})
    _write(r / "task_folders.json", {MIM: "tabc"})
    (r / "predictions.jsonl").write_text(
        json.dumps({"task_id": MIM, "answer": FINAL}) + "\n", encoding="utf-8")
    hit = lambda pm, title: {"pmid": pm, "title": title, "year": "2023", "journal": "J Test"}  # noqa: E731
    _write(r / "retrievals" / "tabc" / "r1.json", {
        "id": "r1", "tool": "pubmed_search", "ok": True,
        "evidence": [hit("111", "Biallelic GENEX variants in patients"), hit("333", "GENEX in cancer"),
                     hit("222", "Mouse model of Genex loss")]})
    _write(r / "retrievals" / "tabc" / "r2.json", {
        "id": "r2", "tool": "pubmed_fetch", "ok": True,
        "evidence": [{"pmid": "111", "title": "Biallelic GENEX variants in patients",
                      "abstract": "We report three families with biallelic GENEX variants.",
                      "mesh": ["Humans"]}]})
    _write(r / "retrievals" / "tabc" / "r3.json", {  # a failed call contributes nothing
        "id": "r3", "tool": "pubmed_search", "ok": False, "evidence": [hit("999", "should not appear")]})
    return r


async def fake_fetch(pmids):
    return [{"pmid": p, "title": f"title {p}", "abstract": f"abstract of {p}", "mesh": [], "pubtype": []}
            for p in pmids]


def responder(prompt, schema):
    """Relevant when the record's text says patients or mouse; unrelated otherwise."""
    out = []
    for block in re.split(r"\n\n(?=\[\d+\] PMID)", prompt):
        m = re.search(r"PMID (\d+)", block)
        if not m or not block.startswith("["):
            continue
        text = block.lower()
        cat = "patients" if "patients" in text else "cause" if "mouse" in text else "unrelated"
        out.append({"pmid": m.group(1), "reason": f"saw {cat}", "about_this_entry": cat != "unrelated",
                    "category": cat, "confidence": "high"})
    return {"verdicts": out}


def test_collect_reads_every_tool_result_and_merges(run):
    got = judge.collect_retrieved(run, "tabc")
    assert set(got) == {"111", "222", "333"}                       # not the failed call's 999
    assert got["111"]["n_retrievals"] == 2
    assert got["111"]["abstract"].startswith("We report")          # merged from the fetch record
    assert got["111"]["journal"] == "J Test"                       # ...without losing the search fields


async def test_judges_every_retrieved_paper_and_the_final_answer(run, tmp_path):
    llm = FakeLLM(responder=responder)
    s = await judge.judge_run(run, llm, fetcher=fake_fetch, records_cache=tmp_path / "pm.json",
                              echo=False)
    rows = [json.loads(x) for x in (run / "judge" / llm.model / "verdicts.jsonl").read_text().splitlines()]
    assert {r["pmid"] for r in rows} == {"111", "222", "333", "444"}   # 444 is in the answer only
    by = {r["pmid"]: r for r in rows}
    assert by["111"]["relevant"] and by["222"]["relevant"]
    assert not by["333"]["relevant"] and by["333"]["category"] == "unrelated"
    assert by["444"]["in_final_answer"] and not by["444"]["in_omim_list"]
    assert s["overall"]["n_unjudged"] == 0


async def test_writes_the_filtered_list_per_disease(run, tmp_path):
    llm = FakeLLM(responder=responder)
    await judge.judge_run(run, llm, fetcher=fake_fetch, records_cache=tmp_path / "pm.json", echo=False)
    out = run / "judge" / llm.model
    kept = json.loads((out / "relevant.json").read_text())
    assert [p["pmid"] for p in kept[MIM]["papers"]] == ["111", "222"]
    assert kept[MIM]["gene"] == "GENEX"
    assert "PMID 111" in (out / "relevant.md").read_text()


async def test_summary_compares_with_omim_and_the_final_answer(run, tmp_path):
    llm = FakeLLM(responder=responder)
    s = await judge.judge_run(run, llm, fetcher=fake_fetch, records_cache=tmp_path / "pm.json", echo=False)
    t = s["per_task"][MIM]
    assert (t["n_retrieved"], t["n_relevant"]) == (4, 2)
    assert t["omim_retrieved"] == 2 and t["omim_kept"] == 2 and t["judge_agreement_with_omim"] == 1.0
    assert t["relevant_not_in_omim"] == 0
    assert t["n_final_answer"] == 2 and t["final_answer_relevant"] == 1   # 111 yes, 444 no
    assert t["final_answer_precision_judged"] == 0.5
    assert t["retrieved_relevant_in_final_answer"] == 0.5                 # 111 of {111, 222}


async def test_the_judge_never_sees_the_answer_key(run, tmp_path):
    llm = FakeLLM(responder=responder)
    await judge.judge_run(run, llm, fetcher=fake_fetch, records_cache=tmp_path / "pm.json", echo=False)
    seen = "\n".join(llm.prompts + llm.systems)
    assert "gold 111" not in seen and "omim.org" not in seen.lower()
    assert "GENEX" in seen and "TD42B" in seen          # the entry's own fields are shown
    assert "in_omim_list" not in seen and "OMIM list" not in seen


async def test_abstracts_come_from_the_run_first_then_pubmed(run, tmp_path):
    llm = FakeLLM(responder=responder)
    asked: list[list[str]] = []

    async def spy(pmids):
        asked.append(list(pmids))
        return await fake_fetch(pmids)

    await judge.judge_run(run, llm, fetcher=spy, records_cache=tmp_path / "pm.json", echo=False)
    assert asked == [["222", "333", "444"]]                 # 111 already had its abstract
    assert any("abstract of 333" in p for p in llm.prompts)


async def test_a_skipped_paper_is_asked_again_and_then_reported(run, tmp_path):
    def drops_333(prompt, schema):
        v = responder(prompt, schema)
        return {"verdicts": [x for x in v["verdicts"] if x["pmid"] != "333"]}

    llm = FakeLLM(responder=drops_333)
    s = await judge.judge_run(run, llm, fetcher=fake_fetch, records_cache=tmp_path / "pm.json", echo=False)
    rows = {json.loads(x)["pmid"]: json.loads(x) for x in
            (run / "judge" / llm.model / "verdicts.jsonl").read_text().splitlines()}
    assert rows["333"]["category"] == judge.UNJUDGED and not rows["333"]["relevant"]
    assert s["overall"]["n_unjudged"] == 1
    assert len(llm.prompts) == 2                            # the batch, then 333 alone


async def test_batches_split_by_size_and_dry_run_calls_no_model(run, tmp_path):
    llm = FakeLLM(responder=responder)
    s = await judge.judge_run(run, llm, batch_size=2, fetcher=fake_fetch,
                              records_cache=tmp_path / "pm.json", dry_run=True, echo=False)
    assert s["dry_run"] and llm.prompts == []
    assert not (run / "judge").exists()
    await judge.judge_run(run, llm, batch_size=2, fetcher=fake_fetch,
                          records_cache=tmp_path / "pm.json", echo=False)
    assert len(llm.prompts) == 2                            # four papers, two per call


async def test_unknown_task_is_an_error(run):
    with pytest.raises(ValueError, match="not in this run"):
        await judge.judge_run(run, FakeLLM(responder=responder), tasks=["000000"], fetcher=None, echo=False)


def test_relevance_follows_the_category_and_about_this_entry():
    assert judge.RELEVANT == {"patients", "cause", "review"}
    assert "other_disorder" not in judge.RELEVANT and "unrelated" not in judge.RELEVANT
    v = lambda **kw: judge.Verdict(pmid="1", reason="r", about_this_entry=True,  # noqa: E731
                                   category="review", confidence="high") .model_copy(update=kw)
    assert judge.is_relevant(v())
    assert not judge.is_relevant(v(about_this_entry=False))      # "the disease in general" is dropped
    assert not judge.is_relevant(v(category="unrelated"))
    assert not judge.is_relevant(None)


def test_resolve_run_by_path_and_by_id(run, tmp_path, monkeypatch):
    assert judge.resolve_run(str(run)) == run
    monkeypatch.setenv("SHELDON_RUNS", str(tmp_path))
    assert judge.resolve_run("run") == run
    with pytest.raises(FileNotFoundError):
        judge.resolve_run("nope")
