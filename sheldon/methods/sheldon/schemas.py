"""What each stage hands back, and the `submit_*` tool generated from it."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

from sheldon.methods.stage import submit_tool


class PlanOut(BaseModel):
    situation: str = Field(default="", description="The problem and its environment, copied verbatim")
    deliverable: str = Field(default="", description="The specification of the final answer, copied verbatim")
    requirements: list[str] = Field(default_factory=list, description="What the answer must contain, one line each")


def _stage_field(stage: str) -> Any:
    return Field(default_factory=list,
                 description=f"Skills to use in the {stage} stage, names exactly as listed; [] for none")


class SkillPlanOut(BaseModel):
    """`skills_mode: select`: the skills each stage will use, chosen from the
    library. One field per stage in `sheldon.core.skills.STAGES`."""

    explore: list[str] = _stage_field("explore")
    select: list[str] = _stage_field("select")
    candidate_analysis: list[str] = _stage_field("candidate_analysis")
    comparative_analysis: list[str] = _stage_field("comparative_analysis")
    exploit: list[str] = _stage_field("exploit")
    finalize: list[str] = _stage_field("finalize")
    reason: str = Field(default="", description="Two or three sentences on why these skills for these stages")


class RegionDraft(BaseModel):
    axis: str = Field(default="", description="The dimension this region splits along")
    name: str = Field(default="", description="Short unique name")
    description: str = Field(default="", description="What falls in this region")
    replaces_axis: str = Field(
        default="", description="Only for a new axis that subsumes an existing one: the axis it replaces"
    )


class MergeDraft(BaseModel):
    space: Literal["h", "o"] = Field(default="h", description="h: hypothesis regions; o: observation regions")
    members: list[str] = Field(default_factory=list, description="Two or more existing regions to fold into one")
    name: str = Field(default="", description="The merged region's name: new, or one of the members")
    axis: str = Field(default="", description="The axis it sits on")
    description: str = Field(default="", description="What the merged region covers")
    why: str = Field(default="", description="Why these belong together, or why they go nowhere apart")


class MergeOut(BaseModel):
    merges: list[MergeDraft] = Field(default_factory=list)


class HypothesisDraft(BaseModel):
    statement: str = Field(default="", description="The claim, stated so it can be tested")
    rationale: str = Field(default="", description="Why it could be true, and what would show it false")
    region: str = Field(default="", description="The hypothesis region it sits in")


class ExploreOut(BaseModel):
    hypothesis_regions: list[RegionDraft] = Field(default_factory=list)
    observation_regions: list[RegionDraft] = Field(default_factory=list)
    hypotheses: list[HypothesisDraft] = Field(default_factory=list)
    revive: list[str] = Field(default_factory=list, description="Ids of shelved hypotheses to bring back")


class SeenDraft(BaseModel):
    """What explore saw while looking: filed as a provisional observation,
    seen and not tested, so it carries no verdict."""

    content: str = Field(default="", description="What was seen, stated so another reader can check it")
    region: str = Field(default="", description="The observation region it belongs to")
    sources: list[str] = Field(default_factory=list, description="What it rests on: the command, query or file")


class ExploreOutSeeing(ExploreOut):
    """`explore_observations: true`: explore also files what it saw."""

    observations: list[SeenDraft] = Field(
        default_factory=list, description="What you saw while looking; provisional, not tested")


class SelectOut(BaseModel):
    chosen: list[str] = Field(default_factory=list, description="Hypothesis ids, most valuable first")
    reasoning: str = ""


class VerdictDraft(BaseModel):
    hypothesis: str = Field(default="", description="Hypothesis id")
    relation: Literal["supports", "refutes", "neutral"] = "neutral"
    why: str = ""


class ObservationDraft(BaseModel):
    content: str = Field(default="", description="What was found, checkable by another reader")
    region: str = Field(default="", description="The observation region it belongs to")
    sources: list[str] = Field(default_factory=list, description="Retrieval ids it rests on")
    verdicts: list[VerdictDraft] = Field(default_factory=list)


class LocalCore(BaseModel):
    """What one local-test iteration reports about one hypothesis, without its
    observations: `LocalOut` for one hypothesis, `LocalResult` per hypothesis
    in a batch."""

    file_path: str = Field(default="", description="Path of the artifact this iteration built, if any")
    statement: str = Field(
        default="",
        description="Only with a revision_basis: the revised claim, stated as a claim (what will happen), "
        "never as a summary of results. Else empty",
    )
    revision_basis: Literal["", "evidence", "approach"] = Field(
        default="",
        description="Why the claim is revised: 'evidence' you gathered contradicts it, or a small change "
        "of 'approach' (not a code fix) should help. Empty when the claim stands",
    )
    rationale: str = Field(default="", description="The evidence or the reasoning behind the revision; empty if none")
    predicts_improvement: bool = Field(
        default=False,
        description="True only if the revised claim predicts a better score than the best so far on this "
        "line. A finding that something does not help is an observation, not a revision",
    )
    notes: str = Field(default="", description="What you built or checked, and what it showed")


class LocalOut(LocalCore):
    observations: list[ObservationDraft] = Field(default_factory=list)
    done: bool = Field(default=False, description="True when another iteration would not add anything")


class LocalResult(LocalCore):
    hypothesis: str = Field(default="", description="Id of the hypothesis this result is for")
    done: bool = Field(default=False, description="True when another iteration on this hypothesis would not add anything")


class LocalBatchOut(BaseModel):
    """One iteration over several hypotheses at once: a result per hypothesis,
    and observations shared between them, each judged against every
    hypothesis it bears on."""

    results: list[LocalResult] = Field(default_factory=list)
    observations: list[ObservationDraft] = Field(default_factory=list)


class EvidenceOut(BaseModel):
    observations: list[ObservationDraft] = Field(default_factory=list)
    summary: str = ""


class ReviseOp(BaseModel):
    hypothesis: str = Field(default="", description="Hypothesis id")
    op: Literal["keep", "repair", "refine", "shelve"] = "keep"
    statement: str = Field(default="", description="refine only: the updated claim")
    rationale: str = Field(default="", description="Why, citing observation ids")


class ReviseOut(BaseModel):
    ops: list[ReviseOp] = Field(default_factory=list)


class PartDraft(BaseModel):
    statement: str = Field(default="", description="One part of the claim, stated as a claim of its own")
    refuted: bool = Field(default=False, description="True if the evidence refutes this part")
    why: str = Field(default="", description="The evidence on this part, citing observation ids")


class ReviseOpSplit(ReviseOp):
    """`exploit_split: true`: a claim that joins several can be split, so
    evidence against one part does not take the others with it."""

    op: Literal["keep", "repair", "refine", "shelve", "split"] = "keep"
    parts: list[PartDraft] = Field(
        default_factory=list, description="split only: the claim's parts, one claim each")


class ReviseOutSplit(BaseModel):
    ops: list[ReviseOpSplit] = Field(default_factory=list)


class FinalOut(BaseModel):
    answer: str = Field(default="", description="The final answer in exactly the requested format")
    file_path: str = Field(default="", description="If the answer is an artifact on disk, its path")
    confidence: float = 0.5


# -- `observation_regions: false`: the same stages with no observation space. The
# tool names stay, so a fixture that answers by tool name still answers.


class ExploreOutNoObs(BaseModel):
    hypothesis_regions: list[RegionDraft] = Field(default_factory=list)
    hypotheses: list[HypothesisDraft] = Field(default_factory=list)
    revive: list[str] = Field(default_factory=list, description="Ids of shelved hypotheses to bring back")


class SeenDraftNoRegion(BaseModel):
    content: str = Field(default="", description="What was seen, stated so another reader can check it")
    sources: list[str] = Field(default_factory=list, description="What it rests on: the command, query or file")


class ExploreOutNoObsSeeing(ExploreOutNoObs):
    observations: list[SeenDraftNoRegion] = Field(
        default_factory=list, description="What you saw while looking; provisional, not tested")


class ObservationDraftNoRegion(BaseModel):
    content: str = Field(default="", description="What was found, checkable by another reader")
    sources: list[str] = Field(default_factory=list, description="Retrieval ids it rests on")
    verdicts: list[VerdictDraft] = Field(default_factory=list)


class LocalOutNoRegion(LocalOut):
    observations: list[ObservationDraftNoRegion] = Field(default_factory=list)


class LocalBatchOutNoRegion(LocalBatchOut):
    observations: list[ObservationDraftNoRegion] = Field(default_factory=list)


class EvidenceOutNoRegion(EvidenceOut):
    observations: list[ObservationDraftNoRegion] = Field(default_factory=list)


SUBMIT_MERGES = submit_tool("submit_merges", "Submit the region merges. Call once, at the end.", MergeOut)
SUBMIT_EXPLORATION = submit_tool("submit_exploration", "Submit regions and hypotheses. Call once, at the end.", ExploreOut)
SUBMIT_SELECTION = submit_tool("submit_selection", "Submit the hypotheses to test this round.", SelectOut)
SUBMIT_LOCAL = submit_tool("submit_local", "Submit this iteration's artifact and findings. Call once, at the end.", LocalOut)
SUBMIT_EVIDENCE = submit_tool("submit_evidence", "Submit the observations gathered. Call once, at the end.", EvidenceOut)
SUBMIT_REVISION = submit_tool("submit_revision", "Submit one decision per hypothesis. Call once, at the end.", ReviseOut)
SUBMIT_FINAL = submit_tool("submit_final", "Submit the final answer. Call once, at the end.", FinalOut)

SUBMIT_EXPLORATION_NO_OBS = submit_tool(
    "submit_exploration", "Submit regions and hypotheses. Call once, at the end.", ExploreOutNoObs
)
SUBMIT_LOCAL_NO_REGION = submit_tool(
    "submit_local", "Submit this iteration's artifact and findings. Call once, at the end.", LocalOutNoRegion
)
SUBMIT_LOCAL_BATCH = submit_tool(
    "submit_local_batch", "Submit this iteration's result for every hypothesis and the observations. Call once, at the end.",
    LocalBatchOut,
)
SUBMIT_LOCAL_BATCH_NO_REGION = submit_tool(
    "submit_local_batch", "Submit this iteration's result for every hypothesis and the observations. Call once, at the end.",
    LocalBatchOutNoRegion,
)
SUBMIT_EVIDENCE_NO_REGION = submit_tool(
    "submit_evidence", "Submit the observations gathered. Call once, at the end.", EvidenceOutNoRegion
)


_EXPLORE = "Submit regions and hypotheses. Call once, at the end."
SUBMIT_EXPLORATION_SEEING = submit_tool("submit_exploration", _EXPLORE, ExploreOutSeeing)
SUBMIT_EXPLORATION_NO_OBS_SEEING = submit_tool("submit_exploration", _EXPLORE, ExploreOutNoObsSeeing)
SUBMIT_REVISION_SPLIT = submit_tool(
    "submit_revision", "Submit one decision per hypothesis. Call once, at the end.", ReviseOutSplit)


class HypothesisDraftNoRegion(BaseModel):
    statement: str = Field(default="", description="The claim, stated so it can be tested")
    rationale: str = Field(default="", description="Why it could be true, and what would show it false")


def _explore_without_hypothesis_regions(o_space: bool, seeing: bool) -> type[BaseModel]:
    """Explore's answer under `hypothesis_regions: false`: no hypothesis map,
    and hypotheses with no region. The observation map and what explore saw
    are as the other two switches leave them."""
    fields: dict[str, Any] = {}
    if o_space:
        fields["observation_regions"] = (list[RegionDraft], Field(default_factory=list))
    fields["hypotheses"] = (list[HypothesisDraftNoRegion], Field(default_factory=list))
    fields["revive"] = (list[str], Field(default_factory=list, description="Ids of shelved hypotheses to bring back"))
    if seeing:
        fields["observations"] = (
            list[SeenDraft if o_space else SeenDraftNoRegion],
            Field(default_factory=list, description="What you saw while looking; provisional, not tested"))
    name = "ExploreOutNoHypothesisRegions" + ("" if o_space else "NoObs") + ("Seeing" if seeing else "")
    return create_model(name, __base__=BaseModel, **fields)


#: (observation regions on, explore files what it saw) -> (answer shape, submit tool)
EXPLORE_NO_HYPOTHESIS_REGIONS: dict[tuple[bool, bool], tuple[type[BaseModel], dict[str, Any]]] = {}
for _o in (True, False):
    for _seeing in (False, True):
        _model = _explore_without_hypothesis_regions(_o, _seeing)
        EXPLORE_NO_HYPOTHESIS_REGIONS[(_o, _seeing)] = (_model, submit_tool("submit_exploration", _EXPLORE, _model))


def explore_schema(o_space: bool, seeing: bool = False, h_space: bool = True) -> tuple[type[BaseModel], dict[str, Any]]:
    """`seeing` (`explore_observations`) adds the observations explore files;
    `h_space` off (`hypothesis_regions: false`) drops the hypothesis map."""
    if not h_space:
        return EXPLORE_NO_HYPOTHESIS_REGIONS[(o_space, seeing)]
    if seeing:
        return ((ExploreOutSeeing, SUBMIT_EXPLORATION_SEEING) if o_space
                else (ExploreOutNoObsSeeing, SUBMIT_EXPLORATION_NO_OBS_SEEING))
    return (ExploreOut, SUBMIT_EXPLORATION) if o_space else (ExploreOutNoObs, SUBMIT_EXPLORATION_NO_OBS)


def revise_schema(split: bool = False) -> tuple[type[BaseModel], dict[str, Any]]:
    """`split` (`exploit_split`) adds the `split` decision and its parts."""
    return (ReviseOutSplit, SUBMIT_REVISION_SPLIT) if split else (ReviseOut, SUBMIT_REVISION)


def local_schema(o_space: bool) -> tuple[type[BaseModel], dict[str, Any]]:
    return (LocalOut, SUBMIT_LOCAL) if o_space else (LocalOutNoRegion, SUBMIT_LOCAL_NO_REGION)


def local_batch_schema(o_space: bool) -> tuple[type[BaseModel], dict[str, Any]]:
    return (LocalBatchOut, SUBMIT_LOCAL_BATCH) if o_space else (LocalBatchOutNoRegion, SUBMIT_LOCAL_BATCH_NO_REGION)


def evidence_schema(o_space: bool) -> tuple[type[BaseModel], dict[str, Any]]:
    return (EvidenceOut, SUBMIT_EVIDENCE) if o_space else (EvidenceOutNoRegion, SUBMIT_EVIDENCE_NO_REGION)


#: every submit tool and its schema, for fixtures that answer by tool name
SUBMIT_SCHEMAS = {
    "submit_merges": MergeOut,
    "submit_exploration": ExploreOut,
    "submit_selection": SelectOut,
    "submit_local": LocalOut,
    "submit_local_batch": LocalBatchOut,
    "submit_evidence": EvidenceOut,
    "submit_revision": ReviseOut,
    "submit_final": FinalOut,
}
