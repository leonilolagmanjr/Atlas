"""Semantic understanding: natural language -> open-ended :class:`SemanticRequest`.

This is the stage the spec places **before** any capability routing:

    USER MESSAGE
      -> SEMANTIC UNDERSTANDING      <-- this module
      -> GOAL REPRESENTATION
      -> REQUIREMENTS / REASONING
      -> CAPABILITY SELECTION
      -> PLANNING -> EXECUTION -> EVIDENCE VALIDATION -> RESPONSE

It is LLM-first with a deterministic *structural* fallback:

* The model is asked to produce a :class:`SemanticRequest` reading (goal,
  subject, operation, evidence requirement, ...). Its structured output is
  recovered defensively; a malformed answer is a non-reading, never a crash.
* The deterministic fallback reasons about the request's **shape** using
  :mod:`reasoning.semantic_analysis` and the semantic topic/subject that the
  existing interpreter already extracted. It never matches an intent keyword
  list, so an unseen phrasing is understood on its structure.
* When the model is available, its reading is *reconciled* with the
  deterministic reading: the model proposes meaning, the deterministic pass
  supplies concrete lexical facts it is sure of (a resolved subject, a
  destination application).

Architectural rule enforced here: this module may not import the capability
registry, the planner, or the executor. Understanding must complete before any
capability decision is taken.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from models_task import Task
from reasoning.semantic_analysis import (
    StructuralReading,
    analyze_structure,
    extract_subject,
)
from reasoning.semantic_request import (
    AMBIGUITY_HIGH,
    AMBIGUITY_LOW,
    AMBIGUITY_MEDIUM,
    EVIDENCE_PREFERRED,
    EVIDENCE_REQUIRED,
    EVIDENCE_UNNECESSARY,
    FRESHNESS_ANY,
    FRESHNESS_CURRENT,
    FRESHNESS_STABLE,
    OP_ACT,
    OP_COMPARE,
    OP_CREATE,
    OP_EXPLAIN,
    OP_IDENTIFY,
    OP_RANK,
    OP_RETRIEVE,
    OP_TRANSFORM,
    OP_UNKNOWN,
    SemanticRequest,
)
# The "does the plan already contain a research step?" predicate lives with the
# research-capability set it tests, in the lower-level evidence policy module.
from reasoning.evidence_policy import _plan_wants_research

#: The conversation runtime's small-talk vocabulary, reused so the evidence policy
#: and the turn classifier agree on what a greeting is. Imported lazily (see
#: :func:`_smart_talk`) because the runtime imports this package.
def _small_talk() -> frozenset[str]:
    from memory.conversation_runtime import _SMALL_TALK

    return _SMALL_TALK

logger = logging.getLogger(__name__)


class SemanticUnderstanding:
    """Produce an open-ended :class:`SemanticRequest` for one user message.

    ``ask`` is the optional model caller. When it is ``None`` the deterministic
    structural reading is used alone, so the layer is fully testable offline and
    never spends inference it does not need.
    """

    def __init__(self, *, ask: Callable[..., str] | None = None) -> None:
        self._ask = ask

    # -- public API -------------------------------------------------------------

    def understand(
        self,
        text: str,
        *,
        task: Task | None = None,
        history: str = "",
        prior_task: Task | None = None,
    ) -> SemanticRequest:
        """Return the semantic reading for ``text``."""

        prompt = (text or "").strip()
        if not prompt:
            return SemanticRequest(goal="", confidence=0.0, notes=["empty request"])

        structure = analyze_structure(prompt)
        deterministic = self._deterministic(prompt, task=task, structure=structure,
                                             prior_task=prior_task, history=history)

        if self._ask is None or task is None:
            return deterministic

        model_reading = self._model_reading(prompt, task=task, history=history,
                                            prior_task=prior_task)
        if model_reading is None:
            return deterministic
        return self._reconcile(model_reading, deterministic, structure=structure)

    # -- LLM path ---------------------------------------------------------------

    def _model_reading(
        self,
        text: str,
        *,
        task: Task,
        history: str,
        prior_task: Task | None,
    ) -> SemanticRequest | None:
        try:
            from reasoning.json_llm import safe_reasoning_call
            from reasoning.prompts import (
                SEMANTIC_UNDERSTANDING_SYSTEM,
                semantic_understanding_user_prompt,
            )

            data = safe_reasoning_call(
                system_prompt=SEMANTIC_UNDERSTANDING_SYSTEM,
                user_prompt=semantic_understanding_user_prompt(
                    request=text,
                    history=history,
                    draft=task.to_dict(),
                    prior_task=prior_task.to_dict() if prior_task is not None else None,
                ),
                ask=self._ask,
            )
        except Exception:  # pragma: no cover - a model failure is a non-reading
            logger.exception("Semantic understanding model call failed")
            return None
        if not isinstance(data, dict):
            return None
        reading = SemanticRequest.from_mapping(data)
        if not reading.goal and not reading.subject:
            return None
        reading.model_assisted = True
        return reading

    # -- deterministic structural path ------------------------------------------

    def _deterministic(
        self,
        text: str,
        *,
        task: Task | None,
        structure: StructuralReading,
        prior_task: Task | None,
        history: str = "",
    ) -> SemanticRequest:
        reading = SemanticRequest()
        subject = _subject_of(task, text)
        reading.subject = subject
        reading.entities = _entities_of(task)
        reading.constraints = list(getattr(task, "constraints", []) or [])
        reading.requested_output = structure.requested_output
        reading.local = structure.local
        reading.comparative = structure.comparative
        reading.criterion = structure.criterion
        reading.criterion_proxy = structure.criterion_proxy
        reading.candidate_set = structure.candidate_set

        # Priority 1: detect current/latest/final-state semantics before routing.
        # The temporal *relation* is read once, from the same vocabulary the temporal
        # resolver owns, so "latest" is recognised as a recency relation rather than
        # by an independent substring check. Reading it here keeps the two layers
        # from disagreeing about what makes a request "latest".
        lower = (text or "").casefold()
        from reasoning.temporal_resolution import temporal_relation

        reading.temporal_relation = temporal_relation(text or "")
        # When the current request does not name a temporal relation but the
        # conversation history does, carry forward the prior temporal context.
        # This is what lets a follow-up like "Who was the Finals MVP?" after
        # "Who won the NBA Finals in 2025?" keep the year 2025 instead of
        # defaulting to the current year. Only a *temporal anchor* (a year or a
        # recency expression) is inherited; non-temporal history is ignored so
        # the carry-forward is narrow and predictable.
        if not reading.temporal_relation and (history or "").strip():
            prior_relation = temporal_relation(history)
            if prior_relation:
                reading.temporal_relation = prior_relation
                reading.notes.append("temporal relation inherited from conversation context")
        reading.latest_request = reading.temporal_relation in {
            "latest", "latest_completed", "newest", "most_recent", "most_recent_completed",
            "current", "currently", "now", "recently", "recent",
        }
        # An explicit year anchors the request to a concrete edition of an event. It
        # is a *historical* fact rather than a live one, so it is recorded as such:
        # the answer is still retrieved, but the request is not "the latest".
        if reading.temporal_relation == "explicit_year":
            reading.historical_knowledge = True
        reading.most_recent_request = reading.latest_request or "most recent" in lower
        # ``current_knowledge`` is derived *after* the freshness requirement is
        # decided, because it is a summary of that decision plus the structural
        # facts. Reading it before freshness would use the field's default and
        # disagree with the requirement the rest of the pipeline consumes.
        reading.ranking = bool(structure.comparative or structure.superlative)
        reading.event_result = bool(structure.event_result)
        reading.deictic_time_question = bool(structure.deictic_time_question)
        reading.unanchored_event_question = bool(structure.unanchored_event_question)
        reading.indirect_request = bool(structure.indirect_request)
        reading.explanatory = bool(structure.explanatory)
        reading.definition = bool(structure.definition)
        reading.entity_lookup = bool(structure.entity_lookup)
        reading.value_seeking = bool(structure.value_seeking)
        # ``dynamic_quantity`` means "the answer is a *value* that changes and must
        # be looked up" (a price, a subscriber count, a version). It is deliberately
        # NOT set for every current-information request: "who won the championship"
        # changes over time but the answer is an *entity*, not a quantity, and
        # treating it as one made the query builder append a market marker to an
        # event question. Currency is read from the value vocabulary, not inferred
        # from freshness.
        reading.dynamic_quantity = bool(not reading.event_result and reading.value_seeking)
        # Freshness is decided before anything that consumes it: ``current_knowledge``
        # is a summary of the freshness decision plus the structural facts, and
        # ``stable_knowledge`` below asks whether the request is a non-current
        # explain/identify request. Computing freshness first keeps the three in
        # agreement instead of letting stable_knowledge read a not-yet-set field.
        reading.freshness_requirement = _freshness_for(task, structure)
        # Now that freshness is known, summarize it. A *definition* is stable
        # whatever vocabulary it contains, so it never counts as current knowledge.
        reading.current_knowledge = (
            reading.freshness_requirement == FRESHNESS_CURRENT
            or structure.intrinsically_current
            or structure.event_result
            or structure.deictic_time_question
            or bool(reading.latest_request)
        ) and not reading.definition
        # The operation is derived from the plan's capabilities and the structural
        # shape, so it is computed before anything that consumes it. The
        # stable_knowledge test below asks whether the request is an
        # explain/identify request that is not current, ranking, or a live
        # quantity; it needs the final operation, not the field's default.
        reading.operation = _operation_for(task, structure, subject=subject)
        # A yes/no "did/do/does <subject> <verb> ...?" question asserts that a
        # specific event or action occurred, so it is a claim to verify, not
        # stable knowledge, even when it names a past year ("Did the Cavaliers
        # sweep the Warriors in the 2015 NBA Finals?"). An "is/are <state>" fact
        # stays stable. A bare pronoun subject ("did this happen?") is anaphoric
        # and left to the unanchored-event handling.
        polar_event_claim = bool(
            structure.question_form
            and re.match(r"^\s*(?:did|do|does)\b", lower)
            and subject
            and not structure.anaphoric
        )
        reading.stable_knowledge = (
            # A definition is established knowledge by construction, whatever noun
            # it names ("what does \"current\" mean in physics?").
            reading.definition
            or (
                # Stable: an explain/identify request that is not current, not a
                # ranking, and not a live quantity.
                not (
                    reading.current_knowledge
                    or reading.ranking
                    or reading.dynamic_quantity
                    or reading.entity_lookup
                    or polar_event_claim
                )
                and reading.operation in {OP_EXPLAIN, OP_IDENTIFY}
            )
        )
        reading.subjective_criterion = bool(
            structure.criterion_subjective or any(
                term in (reading.criterion or "").casefold() for term in (
                    "best", "most famous", "most popular", "greatest", "coolest", "smartest"
                )
            )
        )
        reading.objective_criterion = bool(reading.criterion and not reading.subjective_criterion)
        # The event-result relation is structural: any surface form of "who won /
        # took the title / was crowned / ended up winning" marks the request as a
        # request for a factual outcome, so it is read from the structure rather
        # than from a second list of verbs here.
        reading.final_event_result = bool(structure.event_result or structure.final_event_result)

        # Contextual grounding: the existing Intent Engine already resolved
        # references against the conversation; reuse its reading rather than
        # re-deriving anaphora with new rules.
        intent_context = _intent_context(task)
        reading.context_dependencies = list(getattr(task, "context_references", []) or [])
        reading.contextual = bool(reading.context_dependencies) or bool(
            intent_context.get("contextual")
        ) or bool(intent_context.get("has_reference"))
        reading.subject_is_referent = structure.anaphoric or reading.contextual

        # -- goal (plain language) ---------------------------------------------
        # ``operation`` was already derived above, before stable_knowledge and
        # the evidence policy consumed it, so the goal description is consistent
        # with the rest of the reading.
        reading.goal = _goal_text(reading, structure)

        reading.evidence_requirement, evidence_notes = _evidence_for(reading, structure, task)

        # -- ambiguity ----------------------------------------------------------
        reading.ambiguity = _ambiguity_for(reading, structure, task)

        # -- confidence ---------------------------------------------------------
        reading.confidence = _confidence_for(reading, structure, task)

        reading.notes.extend(structure.markers)
        reading.notes.extend(evidence_notes)
        if reading.subject_is_referent:
            reading.notes.append("subject resolves from conversation context")
        return reading

    # -- reconciliation ---------------------------------------------------------

    @staticmethod
    def _reconcile(
        model: SemanticRequest,
        deterministic: SemanticRequest,
        *,
        structure: StructuralReading,
    ) -> SemanticRequest:
        """Keep the model's meaning, backfill the facts the structure proves.

        A structural fact (a superlative makes the request comparative; an
        intrinsically current noun makes it current) is authoritative because it
        is read from the literal request, exactly as the interpreter trusts its
        own lexical facts over a model guess.
        """

        merged = SemanticRequest(**{**deterministic.to_dict(), **model.to_dict()})
        merged.model_assisted = True

        # Structural facts win where the model is silent or contradicts them.
        if structure.comparative:
            merged.comparative = True
            if not merged.criterion:
                merged.criterion = structure.criterion
            if not merged.criterion_proxy:
                merged.criterion_proxy = structure.criterion_proxy
            if not merged.candidate_set:
                merged.candidate_set = structure.candidate_set
            if merged.operation in {OP_EXPLAIN, OP_RETRIEVE, OP_UNKNOWN}:
                merged.operation = OP_RANK if structure.superlative else OP_COMPARE
        if structure.intrinsically_current or structure.superlative:
            merged.freshness_requirement = FRESHNESS_CURRENT
        if structure.local:
            merged.local = True

        # A concrete subject from the deterministic pass survives a model omission.
        if not merged.subject:
            merged.subject = deterministic.subject
        if not merged.entities:
            merged.entities = deterministic.entities
        if not merged.constraints:
            merged.constraints = deterministic.constraints

        # Evidence requirement is re-derived from the merged reading, so a model's
        # optimistic "unnecessary" cannot survive a proven current/ranking request.
        requirement, notes = _evidence_for(merged, structure, None)
        merged.evidence_requirement = requirement
        merged.notes = list(dict.fromkeys([*deterministic.notes, *model.notes, *notes]))
        if merged.confidence <= 0.0:
            merged.confidence = deterministic.confidence
        return merged


# ---------------------------------------------------------------------------
# Deterministic derivation helpers
# ---------------------------------------------------------------------------


def _intent_context(task: Task | None) -> dict:
    """Return the Intent Engine's resolved conversation context, if any.

    The Intent Engine already ran the reference resolver and recorded its
    ``ResolvedContext``. Reading it here reuses that resolution instead of
    re-deriving anaphora, and it is the signal that makes a follow-up such as
    "how many subscribers does he have?" grounded in the conversation.
    """

    if task is None:
        return {}
    reading = task.context.get("intent_reading")
    if not isinstance(reading, dict):
        return {}
    context = reading.get("context")
    return context if isinstance(context, dict) else {}


def _subject_of(task: Task | None, text: str) -> str:
    """Return the best available subject for the request.

    Preference order matters for correctness:

    1. A *structurally extracted* subject (the grammatical frame of the request).
       This is what makes five differently worded requests about the same thing
       converge: the interpreter's topic extractor only fires on an "about X"
       connector or a search verb, and when it *does* fire on an instruction like
       "what do you know about MrBeast" it captures the whole sentence, so it is
       not trustworthy on its own.
    2. The interpreter's resolved topic / research query, when the structural
       extraction found nothing (e.g. a creation request whose topic came from a
       "list of X" clause rather than a copula frame).

    The raw prompt is never used as the subject, because it carries instruction
    language.
    """

    structural = extract_subject(text)
    # A *second-person* subject ("you", "your capabilities") is not an external
    # entity: a question about Atlas's own abilities must stay a self-query, not be
    # read as a lookup about "you". The self-query judgement belongs to
    # SelfIntrospection; the semantic layer simply must not manufacture an external
    # subject out of a pronoun that refers to Atlas.
    if structural and _is_self_referential(structural):
        return ""
    if structural:
        return structural
    if task is not None:
        entities = task.entities or {}
        for key in ("topic", "research_query", "normalized_topic", "raw_topic"):
            value = str(entities.get(key) or "").strip()
            # A temporal word names *when*, never *what*, so an interpreter that
            # recorded "last night" as the topic must not have it accepted as the
            # subject of a lookup. The resolved period is what qualifies a query.
            if value and not _looks_like_instruction(value) and not _is_temporal_only(value) \
                    and not _is_self_referential(value):
                return value
    return ""


#: Second-person and Atlas-self words. A subject made of these is self-reference,
#: not an external entity to look up.
_SELF_REFERENCE_WORDS: frozenset[str] = frozenset(
    {
        "you", "your", "yours", "yourself", "u", "atlas", "atlas's",
        "your capabilities", "your tools", "your features",
    }
)


def _is_self_referential(value: str) -> bool:
    """True when a subject refers to Atlas itself rather than to the world."""

    lowered = value.casefold().strip(" ?.,'")
    if lowered in _SELF_REFERENCE_WORDS:
        return True
    words = set(re.findall(r"[a-z']+", lowered))
    # "your capabilities" / "your tools": a possessive second-person determiner with
    # no external entity beside it names Atlas's own capabilities.
    if words & {"your", "yours", "yourself"} and not (words - {"your", "yours", "yourself", "the", "and", "of", "a", "an"}):
        return True
    return False


def _is_temporal_only(value: str) -> bool:
    """True when a \"subject\" is really just a time window ("last night")."""

    from reasoning.semantic_analysis import _DEICTIC_TIME_NOUNS

    lowered = value.casefold().strip(" ?.,")
    if not lowered:
        return False
    return any(
        lowered == term or lowered.startswith(term + " ") or lowered.endswith(" " + term)
        for term in _DEICTIC_TIME_NOUNS
    )


#: Frame words that betray an instruction sentence mistakenly stored as a topic.
_INSTRUCTION_MARKERS: tuple[str, ...] = (
    "what do you know", "tell me", "can you", "could you", "give me",
    "show me", "i want", "search for", "look up", "find out",
)


def _looks_like_instruction(value: str) -> bool:
    lowered = value.casefold()
    return any(marker in lowered for marker in _INSTRUCTION_MARKERS)


def _entities_of(task: Task | None) -> list[Any]:
    if task is None:
        return []
    entities: list[Any] = []
    for key, value in (task.entities or {}).items():
        if key in {"topic", "research_query", "normalized_topic", "raw_topic",
                   "topic_reading", "content_type", "transform"}:
            continue
        if value in (None, "", [], {}):
            continue
        entities.append({"kind": key, "value": value})
    return entities


def _operation_for(task: Task | None, structure: StructuralReading, *, subject: str) -> str:
    """Return the requested operation, derived from structure and capabilities."""

    capabilities = {action.capability for action in (task.actions if task else [])}

    if structure.comparative:
        return OP_RANK if structure.superlative else OP_COMPARE

    # A transformation of existing content.
    transformations = list(getattr(task, "transformations", []) or [])
    if "transform" in capabilities or transformations:
        return OP_TRANSFORM

    # A delivery/creation goal: the plan mutates local state or writes an app.
    if capabilities & {
        "applications.write_text", "filesystem.write", "applications.launch_named",
        "filesystem.move", "filesystem.copy", "filesystem.create_folder",
    }:
        return OP_CREATE if "content.generate" in capabilities else OP_ACT
    if capabilities & {"filesystem.list", "filesystem.read", "filesystem.search",
                       "filesystem.search_content", "system.info"}:
        return OP_RETRIEVE
    if any(capability.startswith("computer.") for capability in capabilities):
        return OP_ACT
    if "content.generate" in capabilities:
        return OP_CREATE

    goal = str(getattr(task, "goal", "") or "")
    if goal in {"compare"}:
        return OP_COMPARE
    if goal in {"transform", "summarize", "modify"}:
        return OP_TRANSFORM
    if goal in {"research", "find", "research_and_deliver"}:
        return OP_RETRIEVE
    if goal in {"execute", "organize", "create", "create_and_deliver", "communicate"}:
        return OP_ACT
    if goal == "answer":
        return OP_EXPLAIN
    if goal == "converse":
        return OP_RETRIEVE if structure.question_form else OP_UNKNOWN

    if structure.question_form:
        return OP_EXPLAIN
    if structure.imperative_form:
        return OP_ACT
    if subject:
        return OP_IDENTIFY
    return OP_UNKNOWN


def _goal_text(reading: SemanticRequest, structure: StructuralReading) -> str:
    """Describe the user's goal in plain, open-ended language (not an enum)."""

    subject = reading.subject or "the request"
    if reading.comparative:
        direction = "ranking" if structure.superlative else "comparison"
        criterion = f" by {reading.criterion}" if reading.criterion else ""
        return f"identify the leading candidate in a {direction}{criterion} over {subject}"
    if reading.operation == OP_TRANSFORM:
        return f"transform the previously produced content about {subject}"
    if reading.operation == OP_CREATE:
        return f"create and deliver content about {subject}"
    if reading.operation == OP_ACT:
        return f"perform a computer action regarding {subject}"
    if reading.operation == OP_RETRIEVE:
        return f"obtain {subject} for the user"
    if reading.operation == OP_EXPLAIN:
        return f"explain {subject}" if reading.subject else "explain the requested subject"
    if reading.operation == OP_IDENTIFY:
        return f"identify {subject}"
    return f"satisfy the user's request about {subject}" if reading.subject else "satisfy the user's request"


def _freshness_for(task: Task | None, structure: StructuralReading) -> str:
    """Return current | stable | any from structure and the interpreter's flags."""

    # A *definition* is stable knowledge by construction, whatever noun it names.
    # It is checked first so a temporal word inside the question ("what does
    # \"current\" mean") cannot make it a current-information request.
    if structure.definition:
        return FRESHNESS_STABLE
    if structure.freshness == FRESHNESS_STABLE:
        return FRESHNESS_STABLE
    if (
        structure.freshness == FRESHNESS_CURRENT
        or structure.intrinsically_current
        or structure.superlative
        # A request for the factual outcome of an event ("who won X", "who took
        # the title", "what happened last night") depends on what actually
        # happened, which is a current fact about the world.
        or structure.event_result
        or structure.final_event_result
        or structure.deictic_time_question
    ):
        return FRESHNESS_CURRENT
    if task is not None and getattr(task, "current_information_required", False):
        return FRESHNESS_CURRENT
    if structure.local:
        return FRESHNESS_CURRENT
    return FRESHNESS_ANY


#: Read-only local capabilities. A plan built only from these is answered from
#: this machine; the public web cannot observe local state, so no evidence step is
#: required (and reaching for one would be wrong).
_LOCAL_READ_CAPABILITIES: frozenset[str] = frozenset(
    {
        "filesystem.list", "filesystem.read", "filesystem.search",
        "filesystem.search_content", "filesystem.metadata",
        "system.info", "processes.list", "computer.observe",
        "computer.vision_observe", "computer.find", "computer.windows",
    }
)



def _resolved_locally_read(task: Task | None) -> bool:
    """True when the interpreter resolved this request to local read capabilities.

    A hybrid (a plan that also names a web capability) is deliberately excluded: the
    external facts are genuinely required there and must not be suppressed.
    """

    if task is None:
        return False
    planned = {str(action.capability) for action in (task.actions or []) if action.capability}
    if not planned:
        return False
    if planned & {"web.search", "web.research", "web.fetch", "knowledge_search"}:
        return False
    return bool(planned & _LOCAL_READ_CAPABILITIES)


def _is_conversational(reading: SemanticRequest, structure: StructuralReading) -> bool:
    """True when a turn is conversation, not a request for information.

    A greeting, an acknowledgement, or small talk names no informational goal and
    asks nothing about the world, so it must never trigger research. This is read
    from the *existing* semantic reading - the turn's own operation and structural
    shape - plus the conversation runtime's own small-talk vocabulary, which is the
    architectural owner of that concept, rather than from a second keyword list
    that could drift from the rest of the system.

    Directive and creative turns are handled by their own branches (action /
    transform / create) before this point, so they are not misread here.
    """

    # The turn's subject, when it is a bare greeting/acknowledgement word, is not
    # an external entity to look up: "hi" and "thanks" name nothing.
    subject = str(reading.subject or "").casefold().strip(" ?.!,")
    if subject and subject in _small_talk():
        return True

    informational_ops = {OP_EXPLAIN, OP_IDENTIFY, OP_RETRIEVE}
    if reading.operation not in informational_ops:
        return reading.operation not in {OP_ACT, OP_CREATE, OP_TRANSFORM}
    if structure.question_form:
        return False
    # A non-question "explain/identify" reading whose subject is not a real
    # external entity is conversation, not a factual request.
    return not _is_informational_subject(reading)


def _is_informational_subject(reading: SemanticRequest) -> bool:
    """True when the reading names a real external entity to look up.

    Reuses the subject-validity rules the subject resolver already applies: a
    greeting, a directive fragment, a temporal-only phrase, or self-reference is
    not an informational subject.
    """

    subject = str(reading.subject or "").strip()
    if not subject:
        return False
    if (
        _is_self_referential(subject)
        or _looks_like_instruction(subject)
        or _is_temporal_only(subject)
    ):
        return False
    if subject.casefold().strip(" ?.!,") in _small_talk():
        return False
    # A local request is answered by observation, not by looking an entity up.
    if reading.local:
        return False
    return True


#: A recommendation request ("recommend", "which ... should", "worth buying").
_RECOMMEND_RE = re.compile(
    r"\b(recommend|suggest|which\b[^.?!]*\bshould|what\b[^.?!]*\bshould|worth)\b",
    re.IGNORECASE,
)

#: Signals that a recommendation depends on current market facts (price,
#: availability, "best", "currently"). General advice carries none of these.
_MARKET_RE = re.compile(
    r"\b(buy|purchase|price|pricing|cheap|cheapest|affordable|budget|cost|"
    r"currently|available|availability|best|top|specs|specifications|review|"
    r"dollars?|usd|eur|pesos?|php|under|below|less than|max(?:imum)?)\b",
    re.IGNORECASE,
)


def _evidence_for(
    reading: SemanticRequest,
    structure: StructuralReading,
    task: Task | None,
) -> tuple[str, list[str]]:
    """Decide whether external evidence is required, preferred, or unnecessary.

    Semantic reasoning, not a keyword ruleset. The factors considered are the
    ones the spec names: is the information current; is the request about a real
    external entity; is it a ranking/comparison; is the answer quantitative;
    could it have changed recently; is it subjective; does answering require
    comparison; would a plausible generation be a fabrication?
    """

    notes: list[str] = []

    # 0. A *definition* is stable knowledge by construction ("what does \"current\"
    #    mean in physics?", "define release date"). It is checked first so the
    #    temporal vocabulary in the question cannot be read as a current-information
    #    requirement - the classic metalinguistic false positive.
    if reading.definition:
        notes.append("the request asks for the meaning of a term; stable knowledge")
        return EVIDENCE_UNNECESSARY, notes

    # 0b. An action request is about *doing*, not about *knowing*, so it is exempt
    #     before any current-information reasoning. A temporal relation inherited
    #     from conversation context ("...and open Notepad") describes when the
    #     action happens - it does not make the action a fact to look up. This is
    #     checked early because the current/latest branches below would otherwise
    #     claim it: live testing showed "Open Notepad." firing a spurious public
    #     web search. An action that genuinely needs external facts still gets them
    #     through its own planned research capability (the interpreter plans
    #     web.research for "search the web for X and write it down"), so the plan is
    #     inspected rather than the inherited current-information flag - that flag
    #     is set before this policy runs and would otherwise mask the exemption.
    if reading.operation in {OP_ACT, OP_CREATE} and not _plan_wants_research(task):
        notes.append("the request performs a local action; no external knowledge required")
        return EVIDENCE_UNNECESSARY, notes

    # 0d. A recommendation that depends on current market facts ("which laptop
    #     should I buy", "best/cheapest X available now") is not stable knowledge:
    #     the answer turns on specs, price, and availability that change, so it
    #     must be answered from evidence rather than model memory. General advice
    #     with no market signal ("recommend a way to organize my desk") is left to
    #     the stable path below and does not trigger research.
    market_text = f"{getattr(task, 'user_input', '') or ''} {reading.subject or ''}"
    if (
        reading.subject
        and not reading.local
        and _RECOMMEND_RE.search(market_text)
        and _MARKET_RE.search(market_text)
    ):
        notes.append(
            "a recommendation that depends on current market facts; evidence required"
        )
        return EVIDENCE_REQUIRED, notes

    # 0c. Stable factual knowledge is answerable from established knowledge.
    #
    #     This is the deliberate, enumerated exception to the evidence-first
    #     default below. A definition ("what does \"current\" mean"), an
    #     explanation of how something works ("how does a bloom filter work"),
    #     or a request to identify a stable concept ("what is HTTP") has an
    #     answer that does not change and is not a live event outcome, so
    #     reaching for the web would be noise rather than verification. The
    #     complementary cases - a ranking, a current fact, a live value, an
    #     event result, a named external entity - are NOT stable and fall
    #     through to the evidence-first default.
    #
    #     ``stable_knowledge`` is computed from the final operation and the
    #     freshness decision, so it is the same signal the answerability gate
    #     and the reasoning engine consume downstream.
    if reading.stable_knowledge:
        notes.append(
            "the request is about stable factual knowledge; answered from established "
            "knowledge rather than fresh retrieval"
        )
        return EVIDENCE_UNNECESSARY, notes

    # Priority 1: a ranking/comparison or current/latest fact is not answerable
    # from model memory alone; the evidence gate must block it.
    if reading.comparative or reading.ranking:
        notes.append("ranking/comparison requires evidence to be trustworthy")
        return EVIDENCE_REQUIRED, notes

    if reading.latest_request or reading.most_recent_request or reading.current_knowledge:
        notes.append("the answer depends on current information")
        return EVIDENCE_REQUIRED, notes

    if reading.final_event_result and reading.freshness_requirement == FRESHNESS_CURRENT:
        notes.append("final event result requires fresh evidence")
        return EVIDENCE_REQUIRED, notes

    # 2. Information that changes over time cannot be answered from memory.
    if reading.freshness_requirement == FRESHNESS_CURRENT:
        notes.append("the answer depends on current information")
        return EVIDENCE_REQUIRED, notes

    # 2b. An indirect request ("Can you check what Bitcoin is at?", "Find out which
    #     phone is newest") hands Atlas a question to answer, so it needs the same
    #     evidence treatment as the direct form: it asks Atlas to *find something
    #     out*, which is external evidence, and answering it from model memory
    #     would be answering a question the user asked Atlas to look up.
    if reading.indirect_request and reading.subject:
        notes.append("the user asked Atlas to find this out; external evidence applies")
        return EVIDENCE_PREFERRED, notes

    # 3. A local-machine request is answered from observation, never the web.
    if reading.local:
        notes.append("the request is about this machine; answered from observation")
        return EVIDENCE_UNNECESSARY, notes

    # 3b. A request the interpreter already resolved to a purely local read
    #     capability (a folder listing, a file read, a machine observation) is
    #     answered from this machine. Reaching for public web evidence would be
    #     both wrong and slower: the answer is about local state, which no search
    #     engine can provide. A plan that also names a web capability is a genuine
    #     hybrid and is left to the evidence-first branches below.
    if _resolved_locally_read(task):
        notes.append(
            "the interpreter resolved this to a local capability; answered locally"
        )
        return EVIDENCE_UNNECESSARY, notes

    # 4. A transformation/creation of *given* content needs no new evidence.
    if reading.operation in {OP_TRANSFORM, OP_CREATE} and not _needs_new_facts(task):
        notes.append("the request reshapes content Atlas already has")
        return EVIDENCE_UNNECESSARY, notes

    # 4b. A current-events question with no retrievable subject ("What happened?",
    #     "Did they win?"). There is no entity to look up, so the only honest
    #     answer is that the subject must be established first; answering from
    #     model memory would be inventing a report.
    if reading.unanchored_event_question:
        notes.append("a current-events question with no subject; nothing can be retrieved yet")
        return EVIDENCE_REQUIRED, notes

    # A transformation of content Atlas already has needs no new evidence.

    # 6. Evidence-first default for factual questions.
    #
    #    A question about the world is a request for a *factual claim*, and Atlas
    #    cannot establish that a fact is true (or that its memory of it is not
    #    stale or wrong) without checking it. Treating a grammatically "stable"
    #    question as answerable from model memory is the bypass this gate exists to
    #    remove: live testing had Atlas answer "who won the nba finals in 2015?"
    #    with the wrong team, from memory, with no research. The policy is
    #    therefore: **research first by default for a factual question**, and the
    #    gate blocks the answer if usable evidence does not come back.
    #
    #    The exempt cases are enumerated above and below and are the only things
    #    that legitimately need no research: a definition (metalinguistic), a
    #    local observation, a transformation of content Atlas already has, an
    #    action, and a non-question/conversational turn (a greeting, an
    #    acknowledgement, small talk).
    #
    #    Question form is read from the structural reading (the authoritative
    #    grammatical shape); ``reading.subject`` ensures there is something to look
    #    up, so a subjectless remark is not forced into a search.
    if structure.question_form and reading.subject and not _is_conversational(reading, structure):
        notes.append(
            "a factual question about the world; the answer is a claim that must be "
            "supported by retrieved evidence, not model memory"
        )
        return EVIDENCE_REQUIRED, notes

    # 7. A non-question information request about a real external entity. Reached
    #    when the reading names an external subject but is not phrased as a
    #    question ("tell me about the Roman Empire", "summarize the history of
    #    Rome"). This is still a request for factual content, so evidence is
    #    required for the same reason as priority 6.
    if (
        reading.subject
        and not reading.subject_is_referent
        and reading.operation in {OP_EXPLAIN, OP_IDENTIFY, OP_RETRIEVE}
        and not _is_conversational(reading, structure)
    ):
        notes.append(
            "an information request about an external entity; evidence is required "
            "to state a factual claim"
        )
        return EVIDENCE_REQUIRED, notes

    # 8. An explicit evidence demand the user made (the interpreter's own flag
    #    or an explicit source entity) always wins.
    if task is not None and (getattr(task, "needs_web", False) or task.entities.get("site")):
        notes.append("the user asked for external information")
        return EVIDENCE_REQUIRED, notes

    return EVIDENCE_UNNECESSARY, notes


def _needs_new_facts(task: Task | None) -> bool:
    """True when a create/transform goal still needs facts from outside."""

    if task is None:
        return False
    return bool(getattr(task, "needs_web", False)) or bool(
        getattr(task, "current_information_required", False)
    )


def _ambiguity_for(
    reading: SemanticRequest,
    structure: StructuralReading,
    task: Task | None,
) -> str:
    """Return low | medium | high from genuine, consequential ambiguity.

    A *subjective criterion with no objective proxy* is the canonical medium
    ambiguity: "who is the best Minecraft server" has no measurable answer, so
    Atlas must reason about it rather than invent one. An unresolved subject with
    a request that depends on it is high.
    """

    unresolved = list(getattr(task, "ambiguities", []) or []) if task else []
    if any("unresolved reference" in item for item in unresolved):
        return AMBIGUITY_HIGH
    # An unanchored current-events question ("What happened?", "Did they win?") is
    # not ambiguous in *meaning* - it is under-specified in *subject*. The honest
    # move is to ask which event/team, so it is surfaced the same way as an
    # unresolved reference rather than being answered from model memory.
    if reading.unanchored_event_question and not reading.subject:
        return AMBIGUITY_HIGH
    if structure.criterion_subjective and not structure.criterion_proxy:
        return AMBIGUITY_MEDIUM
    if reading.comparative and not reading.subject and not reading.candidate_set:
        return AMBIGUITY_MEDIUM
    if unresolved:
        return AMBIGUITY_MEDIUM
    if reading.subject_is_referent and not reading.context_dependencies:
        return AMBIGUITY_HIGH
    return AMBIGUITY_LOW


def _confidence_for(
    reading: SemanticRequest,
    structure: StructuralReading,
    task: Task | None,
) -> float:
    base = float(getattr(task, "confidence", 0.0) or 0.0)
    if reading.subject:
        base = max(base, 0.7)
    if reading.comparative and reading.criterion:
        base = max(base, 0.75)
    if not reading.subject and reading.operation in {OP_EXPLAIN, OP_IDENTIFY}:
        base = min(base, 0.5)
    if reading.ambiguity == AMBIGUITY_HIGH:
        base = min(base, 0.4)
    elif reading.ambiguity == AMBIGUITY_MEDIUM:
        base = min(base, 0.7)
    return max(0.0, min(1.0, base))
