"""Run a strict, provider-free benchmark round across all three task families."""

import argparse
import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from secrets import randbits

from . import graph, graph_constraints, graph_demo, graph_round, planning, planning_demo, planning_round
from . import relational, relational_demo
from .benchmark import ENVELOPE_VERSION, GRAPH, PLANNING, RELATIONAL, TaskEnvelope
from .circuit import ENCODED_SIZE
from .construction import (
    ARTIFACT_INSTRUCTIONS, MAX_RATIONALE_LENGTH, ConstructionConfig, ConstructionResult,
    ConstructorTurn, Usage, is_unavailable, run_construction,
)
from .evaluator import DEFAULT_GENERATION_LIMIT
from .neural import FrozenProgrammer, Matrix, ReLU, SparseAffine, programmer_document, unique_fields
from .replay import normalize_elapsed

PROTOCOL = "rwsp-mixed-round-v1"
CANDIDATE_PROTOCOL = "rwsp-mixed-round-v2"
BALANCED_PROTOCOL = "rwsp-mixed-round-v3"
HARD_PROTOCOL = "rwsp-mixed-round-v4"
DENSE_PROTOCOL = "rwsp-mixed-round-v5"
RECURRENT_PROTOCOL = "rwsp-mixed-round-v6"
RECURRENT_PLANNING_PROTOCOL = "rwsp-mixed-round-v7"
RECURRENT_GRAPH_PROTOCOLS = (RECURRENT_PROTOCOL, RECURRENT_PLANNING_PROTOCOL)
DENSE_RELATIONAL_PROTOCOLS = (DENSE_PROTOCOL, *RECURRENT_GRAPH_PROTOCOLS)
HARD_PROTOCOLS = (HARD_PROTOCOL, *DENSE_RELATIONAL_PROTOCOLS)
CALIBRATION_PROTOCOLS = (BALANCED_PROTOCOL, *HARD_PROTOCOLS)
DISJOINT_DRAW_LIMIT = 256

type Goal = relational.RelationalGoal | graph.GraphGoal | planning.PlanningGoal
type Instance = relational.Scene | graph.Graph | planning.Scenario
type Result = relational.RelationalResult | graph.GraphResult | planning.PlanningResult


@dataclass(frozen=True)
class _Family:
    name: str
    version: str
    weight_count: int
    inference_limit: int
    instructions: str
    evaluate: Callable[..., Result]
    oracle: Callable
    reference: Callable[[], FrozenProgrammer]


_FAMILIES = {
    RELATIONAL: _Family(
        "relational", relational.ROUND_FAMILY_VERSION, relational.ROUND_WEIGHT_COUNT,
        relational.ROUND_INFERENCE_WORK, relational_demo.ROUND_FAMILY_INSTRUCTIONS,
        relational.evaluate_relational, relational.relational_expected, relational.round_reference_programmer,
    ),
    GRAPH: _Family(
        "graph", graph.FAMILY_VERSION, graph.WEIGHT_COUNT, graph.INFERENCE_WORK,
        graph_demo.FAMILY_INSTRUCTIONS, graph.evaluate_graph, graph.solve_graph, graph.reference_programmer,
    ),
    PLANNING: _Family(
        "planning", planning.FAMILY_VERSION, planning.WEIGHT_COUNT, planning.INFERENCE_WORK,
        planning_demo.FAMILY_INSTRUCTIONS, planning.evaluate_planning, planning.optimal_reward,
        planning.reference_programmer,
    ),
}
_CANDIDATE_GRAPH = replace(
    _FAMILIES[GRAPH],
    version=graph_constraints.FAMILY_VERSION,
    instructions=graph_round.FAMILY_INSTRUCTIONS,
    reference=graph_constraints.reference_programmer,
)
OUTPUT_WIDTH = max(family.weight_count for family in _FAMILIES.values())
CONFIG = ConstructionConfig(
    "local", "mixed-reference", 2,
    inference_limit=max(family.inference_limit for family in _FAMILIES.values()),
)
CANDIDATE_CONFIG = replace(CONFIG, model="mixed-candidate-reference")
INSTRUCTIONS = f"""Build one reusable neural programmer B for every task family. Calculate
its weights analytically. Fitting weights to examples or score feedback is prohibited.
Describe how you derived the weights and any revisions in your rationale.

Return one JSON object per action. Use "action": "test" and a "task_id" from development_tasks
to test on a public task. Use "action": "submit" to freeze and end construction. Include a
"rationale" of at most {MAX_RATIONALE_LENGTH} characters and either "artifact" or "program".

The first field of the {ENCODED_SIZE}-scalar task envelope identifies the family.
B always emits {OUTPUT_WIDTH} finite values. Read the family contract for the
specialist weight order. Its weights start at output zero. Any remaining outputs
are padding and must also be finite. C sees only fresh instance observations
and starts from its initial state on every instance.

""" + ARTIFACT_INSTRUCTIONS


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def _families(protocol: str) -> dict[int, _Family]:
    if protocol == PROTOCOL:
        return _FAMILIES
    if protocol in (CANDIDATE_PROTOCOL, BALANCED_PROTOCOL):
        return {**_FAMILIES, GRAPH: _CANDIDATE_GRAPH}
    if protocol in HARD_PROTOCOLS:
        from . import hard_graph, hard_planning

        relational_family = replace(
            _FAMILIES[RELATIONAL], version=relational.COMPOSITION_FAMILY_VERSION,
            instructions=relational_demo.COMPOSITION_FAMILY_INSTRUCTIONS,
            reference=relational.composition_reference_programmer,
        )
        if protocol in DENSE_RELATIONAL_PROTOCOLS:
            from . import dense_relational

            relational_family = _Family(
                "relational", dense_relational.FAMILY_VERSION, dense_relational.WEIGHT_COUNT,
                dense_relational.INFERENCE_WORK, dense_relational.FAMILY_INSTRUCTIONS,
                dense_relational.evaluate_relational, dense_relational.expected, dense_relational.reference_programmer,
            )
        graph_family = hard_graph
        if protocol in RECURRENT_GRAPH_PROTOCOLS:
            from . import recurrent_graph

            graph_family = recurrent_graph
        planning_family = hard_planning
        if protocol == RECURRENT_PLANNING_PROTOCOL:
            from . import recurrent_planning

            planning_family = recurrent_planning
        return {
            RELATIONAL: relational_family,
            GRAPH: _Family(
                "graph", graph_family.FAMILY_VERSION, graph_family.WEIGHT_COUNT, graph_family.INFERENCE_WORK,
                graph_family.FAMILY_INSTRUCTIONS, graph_family.evaluate_graph, graph_family.solve_graph,
                graph_family.reference_programmer,
            ),
            PLANNING: _Family(
                "planning", planning_family.FAMILY_VERSION, planning_family.WEIGHT_COUNT,
                planning_family.INFERENCE_WORK, planning_family.FAMILY_INSTRUCTIONS, planning_family.evaluate_planning,
                hard_planning.optimal_reward, planning_family.reference_programmer,
            ),
        }
    raise ValueError("unknown mixed round protocol")


def config_for_protocol(protocol: str) -> ConstructionConfig:
    if protocol == PROTOCOL:
        return CONFIG
    if protocol in HARD_PROTOCOLS:
        return replace(CANDIDATE_CONFIG, model="mixed-hard-reference",
                       inference_limit=max(family.inference_limit for family in _families(protocol).values()))
    return CANDIDATE_CONFIG


@dataclass(frozen=True)
class MixedTask:
    goal: Goal
    instances: tuple[Instance, ...]
    tier: str
    protocol: str | None = None

    def __post_init__(self):
        if isinstance(self.goal, relational.RelationalGoal) and self.goal.rule is None:
            raise ValueError("the mixed round requires relational v2 goals")

    @property
    def envelope(self) -> TaskEnvelope:
        return self.goal.envelope()

    @property
    def task_id(self) -> str:
        return self.goal.task_id

    @property
    def _family(self) -> _Family:
        if self.protocol is not None:
            return _families(self.protocol)[self.envelope.family]
        if isinstance(self.goal, graph_constraints.GraphConstraintGoal):
            return _CANDIDATE_GRAPH
        return _FAMILIES[self.envelope.family]

    @property
    def family(self) -> str:
        return self._family.name

    @property
    def family_version(self) -> str:
        return self._family.version

    @property
    def weight_count(self) -> int:
        return self._family.weight_count

    @property
    def inference_limit(self) -> int:
        return self._family.inference_limit

    def document(self) -> dict:
        return json.loads(_json_bytes({
            "task_id": self.task_id,
            "family": self.family,
            "family_version": self.family_version,
            "tier": self.tier,
            "weight_count": self.weight_count,
            "inference_limit": self.inference_limit,
            "goal": asdict(self.goal),
            "encoded": list(self.envelope.encoded()),
            "instances": [
                {"instance_id": instance.instance_id, "input": asdict(instance)} for instance in self.instances
            ],
        }))


@dataclass(frozen=True)
class MixedManifest:
    seed: int
    tasks: tuple[MixedTask, ...]
    protocol: str = PROTOCOL

    def document(self) -> dict:
        return {
            "protocol": self.protocol,
            "envelope_version": ENVELOPE_VERSION,
            "seed": f"{self.seed:032x}",
            "output_width": OUTPUT_WIDTH,
            "tasks": [task.document() for task in self.tasks],
        }

    @property
    def sha256(self) -> str:
        return sha256(_json_bytes(self.document())).hexdigest()


def _relational_tasks(drawn) -> tuple[MixedTask, ...]:
    return tuple(MixedTask(goal, scenes, relational_demo.TIERS[goal.rule]) for goal, scenes in drawn)


def development_tasks(*, protocol: str = PROTOCOL) -> tuple[MixedTask, ...]:
    """Return the public task and instance split used during construction."""
    _families(protocol)
    if protocol in HARD_PROTOCOLS:
        from . import hard_graph, hard_planning

        if protocol in DENSE_RELATIONAL_PROTOCOLS:
            from . import dense_relational

            relational_tasks = dense_relational.development_tasks()
        else:
            relational_tasks = tuple((relational_demo.composition_tier(goal), goal, scenes)
                                     for goal, scenes in relational_demo.composition_development_tasks())
        graph_tasks = hard_graph.graph_development_tasks
        if protocol in RECURRENT_GRAPH_PROTOCOLS:
            from .recurrent_graph import development_tasks as graph_tasks
        if protocol == RECURRENT_PLANNING_PROTOCOL:
            from .recurrent_planning import development_tasks as planning_development

            planning_tasks = planning_development()
        else:
            planning_tasks = tuple((tier, goal, scenarios) for tier, (goal, scenarios) in zip(
                hard_planning.DEVELOPMENT_TIERS, hard_planning.round_development_tasks(), strict=True,
            ))
        return tuple(MixedTask(goal, scenes, tier, protocol) for tier, goal, scenes in relational_tasks) + tuple(
            MixedTask(goal, graphs, tier, protocol)
            for tier, goal, graphs in graph_tasks()
        ) + tuple(MixedTask(goal, scenarios, tier, protocol) for tier, goal, scenarios in planning_tasks)
    relational_tasks = _relational_tasks(relational_demo.round_development_tasks())
    if protocol in (CANDIDATE_PROTOCOL, BALANCED_PROTOCOL):
        return relational_tasks + tuple(
            MixedTask(goal, graphs, "local" if goal.ones_quota == graph_round.UNBOUNDED else "quota")
            for goal, graphs in graph_round.graph_development_tasks()
        ) + tuple(
            MixedTask(goal, scenarios, tier)
            for tier, (goal, scenarios) in zip(
                ("resource", "deadline_precedence", "deadline_precedence"),
                planning_round.round_development_tasks(), strict=True,
            )
        )
    return relational_tasks + (
        MixedTask(graph_demo.DEVELOPMENT_GOAL, (graph_demo.DEVELOPMENT_GRAPH,), "labeling"),
        MixedTask(planning_demo.DEVELOPMENT_GOAL, (planning_demo.DEVELOPMENT_SCENARIO,), "resource"),
    )


def draw_mixed_manifest(seed: int, *, protocol: str = PROTOCOL) -> MixedManifest:
    """Reproduce the ordered private holdout from its 128-bit seed."""
    _families(protocol)
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("mixed round seed must be a 128-bit unsigned integer")

    def family_seed(family: int) -> int:
        generator = CANDIDATE_PROTOCOL if protocol == BALANCED_PROTOCOL else protocol
        digest = sha256(_json_bytes((generator, seed, family))).digest()
        return int.from_bytes(digest[:16], "big")

    if protocol in HARD_PROTOCOLS:
        from . import hard_graph, hard_planning

        if protocol in DENSE_RELATIONAL_PROTOCOLS:
            from . import dense_relational

            relational_tasks = dense_relational.draw_round(family_seed(RELATIONAL))
        else:
            old_tasks = relational_demo.draw_relational_composition_round(family_seed(RELATIONAL))[1:]
            relational_tasks = tuple((relational_demo.composition_tier(goal), goal, scenes) for goal, scenes in old_tasks)
        draw_graph = hard_graph.draw_graph_round
        if protocol in RECURRENT_GRAPH_PROTOCOLS:
            from .recurrent_graph import draw_round as draw_graph
        if protocol == RECURRENT_PLANNING_PROTOCOL:
            from .recurrent_planning import draw_round as draw_planning

            planning_tasks = draw_planning(family_seed(PLANNING))
        else:
            planning_tasks = tuple((tier, goal, scenarios) for tier, (goal, scenarios) in zip(
                hard_planning.PLANNING_TIERS, hard_planning.draw_planning_round(family_seed(PLANNING)), strict=True,
            ))
        tasks = tuple(MixedTask(goal, scenes, tier, protocol) for tier, goal, scenes in relational_tasks) + tuple(
            MixedTask(goal, graphs, tier, protocol)
            for tier, goal, graphs in draw_graph(family_seed(GRAPH))
        ) + tuple(MixedTask(goal, scenarios, tier, protocol) for tier, goal, scenarios in planning_tasks)
        return MixedManifest(seed, tasks, protocol)

    relational_tasks = _relational_tasks(relational_demo.draw_relational_round(family_seed(RELATIONAL)))
    if protocol in (CANDIDATE_PROTOCOL, BALANCED_PROTOCOL):
        graph_tasks = tuple(
            MixedTask(goal, graphs, tier)
            for tier, goal, graphs in graph_round.draw_graph_round(family_seed(GRAPH))
        )
        planning_tasks = tuple(
            MixedTask(goal, scenarios, tier)
            for tier, (goal, scenarios) in zip(
                planning_round.PLANNING_TIERS, planning_round.draw_planning_round(family_seed(PLANNING)), strict=True,
            )
        )
        if protocol == BALANCED_PROTOCOL:
            relational_tasks = relational_tasks[1:]
            graph_tasks = graph_tasks[:1] + graph_tasks[2:]
        return MixedManifest(seed, relational_tasks + graph_tasks + planning_tasks, protocol)

    graph_goal, graphs = graph_demo.draw_graph_holdout(family_seed(GRAPH))
    planning_goal, scenarios = planning_demo.draw_planning_holdout(family_seed(PLANNING))
    return MixedManifest(
        seed,
        relational_tasks + (
            MixedTask(graph_goal, graphs, "labeling"),
            MixedTask(planning_goal, scenarios, "precedence"),
        ),
    )


def draw_disjoint_manifest(
    exposed: tuple[MixedManifest, ...] = (), *, seed_source: Callable[[int], int] = randbits,
    protocol: str = BALANCED_PROTOCOL,
) -> MixedManifest:
    """Take the first balanced draw with fresh goals and observations across exposed splits."""
    if protocol not in CALIBRATION_PROTOCOLS:
        raise ValueError("disjoint draws require a balanced calibration protocol")
    seen = _exposed_tasks(exposed, protocol)
    for _ in range(DISJOINT_DRAW_LIMIT):
        manifest = draw_mixed_manifest(seed_source(128), protocol=protocol)
        if _eligible(manifest.tasks, seen):
            return manifest
    raise ValueError("could not draw an eligible balanced manifest from the remaining goals and observations")


def _exposed_tasks(exposed: tuple[MixedManifest, ...], protocol: str) -> tuple[MixedTask, ...]:
    return development_tasks(protocol=protocol) + tuple(task for suite in exposed for task in suite.tasks)


def _eligible(tasks: tuple[MixedTask, ...], seen: tuple[MixedTask, ...]) -> bool:
    goals = {(task.family, task.envelope.encoded()) for task in seen}
    task_ids = {task.task_id for task in seen}
    instances = {(task.family, item.instance_id) for task in seen for item in task.instances}
    return all(
        (task.family, task.envelope.encoded()) not in goals and task.task_id not in task_ids
        and all((task.family, case.instance_id) not in instances for case in task.instances)
        for task in tasks
    ) and _distinct_behaviors(tasks, seen)


def _accepted_outputs(goal: Goal, case: Instance) -> tuple:
    if isinstance(goal, relational.RelationalGoal):
        return relational.relational_expected(goal, case)
    if isinstance(goal, graph.GraphGoal):
        return tuple(labels for labels in graph.ASSIGNMENTS if graph.graph_matches(labels, goal, case))
    return planning.certify_planning(goal, case)[1]


def _distinct_behaviors(tasks: tuple[MixedTask, ...], seen: tuple[MixedTask, ...]) -> bool:
    if any(task.protocol in HARD_PROTOCOLS for task in tasks):
        return _distinct_hard_behaviors(tasks, seen)
    for family in _FAMILIES.values():
        new = tuple(task for task in tasks if task.family == family.name)
        previous = tuple(task for task in seen if task.family == family.name)
        witnesses = tuple(dict.fromkeys(case for task in (*new, *previous) for case in task.instances))
        prior = {tuple(_accepted_outputs(task.goal, case) for case in witnesses) for task in previous}
        current = {tuple(_accepted_outputs(task.goal, case) for case in witnesses) for task in new}
        if len(current) != len(new) or not current.isdisjoint(prior):
            return False
    return True


def _distinct_hard_behaviors(tasks: tuple[MixedTask, ...], seen: tuple[MixedTask, ...]) -> bool:
    from . import hard_graph, hard_planning

    def accepted(task, case):
        if task.family == "relational":
            return task._family.oracle(task.goal, case)
        if task.family == "graph":
            if task.protocol in RECURRENT_GRAPH_PROTOCOLS:
                from .recurrent_graph import accepted_assignments

                return accepted_assignments(task.goal, case)
            return hard_graph.accepted_assignments(task.goal, case)
        return hard_planning.certify_planning(task.goal, case)[1]

    def behavior_group(task):
        if task.family == "planning" and task.protocol in HARD_PROTOCOLS:
            return hard_planning.FAMILY_VERSION
        return task.family_version

    for version in {behavior_group(task) for task in tasks}:
        current = tuple(task for task in tasks if behavior_group(task) == version)
        prior = tuple(task for task in seen if behavior_group(task) == version)
        witnesses = tuple(dict.fromkeys(case for task in (*current, *prior) for case in task.instances))
        current_signatures = {tuple(accepted(task, case) for case in witnesses) for task in current}
        prior_signatures = {tuple(accepted(task, case) for case in witnesses) for task in prior}
        if len(current_signatures) != len(current) or not current_signatures.isdisjoint(prior_signatures):
            return False
    return True


def validate_disjoint_manifest(manifest: MixedManifest, exposed: tuple[MixedManifest, ...] = ()) -> None:
    """Check the composition, observation and finite witness exclusions on a saved draw."""
    if manifest.protocol not in CALIBRATION_PROTOCOLS:
        raise ValueError("disjoint draws require a balanced calibration protocol")
    if manifest != draw_mixed_manifest(manifest.seed, protocol=manifest.protocol) or not _eligible(
        manifest.tasks, _exposed_tasks(exposed, manifest.protocol),
    ):
        raise ValueError("manifest differs from the eligible balanced draw")


def check_two_round_pool(exposed: tuple[MixedManifest, ...], *, protocol: str = BALANCED_PROTOCOL) -> bool:
    """Check goal and observation capacity with diagnostic seeds excluded from release sampling."""
    seen = _exposed_tasks(exposed, protocol)
    eligible = []
    for seed in range(160):
        manifest = draw_mixed_manifest(seed, protocol=protocol)
        if _eligible(manifest.tasks, seen):
            if any(_eligible(manifest.tasks, seen + prior.tasks) for prior in eligible):
                return True
            eligible.append(manifest)
    return False


def evaluate_mixed_task(
    programmer: FrozenProgrammer | bytes | None,
    task: MixedTask,
    *,
    generation_limit: int = DEFAULT_GENERATION_LIMIT,
    inference_limit: int | None = None,
) -> Result:
    """Generate on the task envelope and use the family evaluator with a fixed C layout."""
    if inference_limit is None:
        inference_limit = task.inference_limit
    if type(inference_limit) is not int or inference_limit < 0:
        raise ValueError("inference limit must be a nonnegative integer")
    return task._family.evaluate(
        programmer, task.goal, task.instances, generation_limit=generation_limit,
        inference_limit=min(inference_limit, task.inference_limit), output_width=OUTPUT_WIDTH,
    )


def reference_programmer(*, protocol: str = PROTOCOL) -> FrozenProgrammer:
    """Combine the analytical family readouts in one feed-forward neural graph."""
    if protocol == RECURRENT_PLANNING_PROTOCOL:
        from .recurrent_planning import mixed_reference

        return mixed_reference(reference_programmer(protocol=RECURRENT_PROTOCOL))
    families = _families(protocol)
    # The two activations per family sum to the absolute distance from its ID.
    identity = tuple((0, column, 1) for column in range(ENCODED_SIZE))
    distances = tuple(row for family in families for row in ((-family, 0, 1), (family, 0, -1)))

    # Every feature is nonnegative and bounded by the largest possible planning cap.
    # Suppress the entire bank (including its constant channel) on a family mismatch.
    bound = 255 if protocol in HARD_PROTOCOLS else len(planning.JOBS) * planning.MAX_COST
    bank_width = ENCODED_SIZE + 1
    gated = []
    for index in range(len(families)):
        distance = ENCODED_SIZE + 2 * index
        penalty = (distance, -bound, distance + 1, -bound)
        gated.append((1, *penalty))
        gated.extend((*row, *penalty) for row in identity)

    combined = [[0] for _ in range(OUTPUT_WIDTH)]
    for index, family in enumerate(families.values()):
        layer, = family.reference().layers
        assert isinstance(layer, SparseAffine) and len(layer.rows) == family.weight_count
        offset = index * bank_width
        for target, row in zip(combined, layer.rows):
            if row[0]:
                target.extend((offset, row[0]))
            for column, coefficient in zip(row[1::2], row[2::2], strict=True):
                target.extend((offset + 1 + column, coefficient))
    readout: Matrix = tuple(map(tuple, combined))
    return FrozenProgrammer((
        SparseAffine(identity + distances), ReLU(), SparseAffine(tuple(gated)), ReLU(), SparseAffine(readout),
    ))


def offline_constructor(context: dict) -> ConstructorTurn:
    return ConstructorTurn({
        "action": "submit",
        "rationale": "Gate the envelope by family and combine its analytical specialist-weight rows.",
        "artifact": programmer_document(reference_programmer(protocol=context.get("protocol", PROTOCOL))),
    })


def close_attempt(constructor, config: ConstructionConfig, protocol: str) -> ConstructionResult:
    """Run a construction attempt with only the public development material."""
    public_tasks = {task.task_id: task for task in development_tasks(protocol=protocol)}
    development = {}
    for task_id, task in public_tasks.items():
        record = task.document()
        for instance, row in zip(task.instances, record["instances"], strict=True):
            row["reference"] = task._family.oracle(task.goal, instance)
        development[task_id] = record
    return run_construction(
        constructor, public_tasks, config=config,
        public_context=_json_bytes({
            "protocol": protocol,
            "envelope_version": ENVELOPE_VERSION,
            "config": asdict(config),
            "output_width": OUTPUT_WIDTH,
            "instructions": INSTRUCTIONS,
            "family_contracts": {family.name: family.instructions for family in _families(protocol).values()},
            "development_tasks": development,
        }),
        evaluate_task=evaluate_mixed_task,
    )


def _attempt_document(attempt_id: str, attempt: ConstructionResult, manifest: MixedManifest) -> dict:
    scores = {}
    tasks = []
    for task in manifest.tasks:
        result = evaluate_mixed_task(
            attempt.artifact, task, generation_limit=attempt.config.generation_limit,
            inference_limit=attempt.config.inference_limit,
        )
        tasks.append({"task_id": task.task_id, "result": asdict(result)})
        count = scores.setdefault(task.family, {
            "exact_tasks": 0, "total_tasks": 0, "correct_instances": 0, "total_instances": 0,
        })
        count["exact_tasks"] += result.exact_success
        count["total_tasks"] += 1
        count["correct_instances"] += result.correct_instances
        count["total_instances"] += result.total_instances
    return {
        "attempt_id": attempt_id,
        "construction": attempt.audit_document(),
        "tasks": tasks,
        "scores": None if is_unavailable(attempt.failure) else scores,
    }


def score_attempts(attempts: Mapping[str, ConstructionResult], manifest: MixedManifest) -> dict:
    """Score a closed cohort on a common manifest, allowing distinct model cohorts to share a draw."""
    if len({attempt.config for attempt in attempts.values()}) != 1:
        raise ValueError("mixed round attempts must share one construction config")
    return json.loads(_json_bytes({
        "protocol": manifest.protocol,
        "manifest": manifest.document(),
        "manifest_sha256": manifest.sha256,
        "attempts": [_attempt_document(attempt_id, attempt, manifest) for attempt_id, attempt in attempts.items()],
    }))


def run_round(
    constructors: Mapping[str, Callable[[dict], ConstructorTurn]] | None = None,
    *,
    seed: int | None = None,
    seed_source: Callable[[int], int] = randbits,
    config: ConstructionConfig | None = None,
    protocol: str = PROTOCOL,
) -> dict:
    """Close every construction attempt before drawing and scoring a shared manifest."""
    _families(protocol)
    if config is None:
        config = config_for_protocol(protocol)
    if constructors is None:
        constructors = {"reference": offline_constructor}
    if not constructors or any(
        type(attempt_id) is not str or not attempt_id.strip() or not callable(constructor)
        for attempt_id, constructor in constructors.items()
    ):
        raise ValueError("provide constructors with distinct nonempty attempt IDs")
    attempts = {
        attempt_id: close_attempt(constructor, config, protocol) for attempt_id, constructor in constructors.items()
    }
    manifest = draw_mixed_manifest(seed_source(128) if seed is None else seed, protocol=protocol)
    return score_attempts(attempts, manifest)


def _recorded_turn(event: dict, terminal_failure: str | None) -> ConstructorTurn:
    usage = Usage(**event["usage"])
    action = {
        field: event[field] for field in ("action", "rationale", "task_id") if event[field] is not None
    }
    failure = event["failure"]
    if not action and failure == terminal_failure and failure is not None:
        return ConstructorTurn(None, usage, failure)
    if failure == "invalid_action":
        # The audit keeps the parsed fields even when the original payload is unusable.
        return ConstructorTurn({**action, "invalid": True}, usage)
    if "source" in event or failure == "invalid_program":
        action["program"] = event.get("source")
    else:
        action["artifact"] = event["candidate"]
    return ConstructorTurn(action, usage)


def _summary(report: dict) -> dict:
    return {
        "manifest_sha256": report["manifest_sha256"],
        "attempts": [{
            "attempt_id": attempt["attempt_id"],
            "receipt": attempt["construction"]["receipt"],
            "failure": attempt["construction"]["failure"],
            "scores": attempt["scores"],
        } for attempt in report["attempts"]],
    }


def replay(report: dict) -> dict:
    """Refreeze every recorded B, redraw the manifest, and verify behavioral outcomes."""
    try:
        protocol = report["protocol"]
        _families(protocol)
        attempts = {}
        for row in report["attempts"]:
            attempt_id = row["attempt_id"]
            if type(attempt_id) is not str or not attempt_id.strip() or attempt_id in attempts:
                raise ValueError("invalid or duplicate recorded attempt ID")
            audit = row["construction"]
            config = ConstructionConfig(**audit["public_context"]["config"])
            events = audit["events"]
            turns = iter(
                _recorded_turn(event, audit["failure"] if index == len(events) - 1 else None)
                for index, event in enumerate(events)
            )
            attempts[attempt_id] = close_attempt(lambda _: next(turns), config, protocol)
        if not attempts:
            raise ValueError("mixed round report must contain a construction attempt")
        manifest = draw_mixed_manifest(int(report["manifest"]["seed"], 16), protocol=protocol)
        expected = score_attempts(attempts, manifest)
        if _json_bytes(normalize_elapsed(expected, preserve_submissions=True)) != _json_bytes(
            normalize_elapsed(report, preserve_submissions=True)
        ):
            raise ValueError("recorded construction, manifest, or scores differ from replay")
    except (AttributeError, KeyError, TypeError, RecursionError) as error:
        raise ValueError("invalid mixed round report") from error
    return _summary(expected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="freeze and score the reference B, then save a new report")
    run.add_argument("report", type=Path)
    run.add_argument("--seed", type=int, help="fix the local holdout seed for reproduction")
    variants = run.add_mutually_exclusive_group()
    variants.add_argument("--hard", action="store_const", const=HARD_PROTOCOL, dest="protocol")
    variants.add_argument("--dense", action="store_const", const=DENSE_PROTOCOL, dest="protocol")
    variants.add_argument("--recurrent", action="store_const", const=RECURRENT_PROTOCOL, dest="protocol")
    variants.add_argument("--schedule", action="store_const", const=RECURRENT_PLANNING_PROTOCOL, dest="protocol")
    playback = commands.add_parser("replay", help="verify a report offline")
    playback.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run_round(seed=args.seed, protocol=args.protocol or PROTOCOL)
            with args.report.open("xb") as stream:
                stream.write(_json_bytes(report) + b"\n")
            summary = _summary(report)
        else:
            summary = replay(json.loads(args.report.read_bytes(), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(summary, sort_keys=True))
    return int(any(
        attempt["scores"] is None or any(
            family["exact_tasks"] != family["total_tasks"] for family in attempt["scores"].values()
        )
        for attempt in summary["attempts"]
    ))


if __name__ == "__main__":
    raise SystemExit(main())
