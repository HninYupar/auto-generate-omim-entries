"""`sheldon_triage`: SHELDON, then the triage stage over everything it retrieved."""

from __future__ import annotations

from sheldon.core.registry import methods
from sheldon.core.types import Prediction, RunContext, Task
from sheldon.methods.sheldon.loop import Sheldon
from sheldon.methods.sheldon_triage.triage import triage


@methods.register("sheldon_triage")
class SheldonTriage(Sheldon):
    name = "sheldon_triage"
    blurb = "SHELDON, then an LLM triage of every retrieved paper the final answer left out"
    version = "hd-8d+triage1"

    async def run(self, task: Task, ctx: RunContext) -> Prediction:
        pred = await super().run(task, ctx)
        # Triage applies to answers that are lists of PMIDs (the OMIM benchmark).
        if not self.param("triage", True) or getattr(ctx.benchmark, "answer_kind", "") != "pmid_list":
            return pred
        before = [str(p) for p in (pred.answer or [])] if isinstance(pred.answer, list) else []
        try:
            answer, usage, report = await triage(task, ctx, before, self.param)
        except Exception as e:  # noqa: BLE001 - never lose SHELDON's answer to a triage fault
            ctx.trace.log("triage.error", error=f"{type(e).__name__}: {e}")
            return pred
        pred.answer = answer
        pred.attempts = [answer]
        pred.usage = pred.usage + usage
        pred.extra = {**pred.extra, "answer_before_triage": before, "triage_kept": report.get("kept", []),
                      "triage_n_candidates": report.get("n_candidates", 0)}
        return pred
