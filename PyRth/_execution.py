"""Plan validation and execution for PyRth's fixed workflows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from typing import Protocol

    from ._evaluation_graph import (
        Excitation as ExcitationSpec, Fit, Identification, Identify as IdentifySpec, Node,
        Optimize as OptimizeSpec, Predict as PredictSpec, Temperatures,
    )

    class _SnapshotRuntime(Protocol):
        Identify: type[IdentifySpec]
        Optimize: type[OptimizeSpec]
        Predict: type[PredictSpec]
        Excitation: type[ExcitationSpec]
        def _identify(self, node: IdentifySpec) -> Identification: ...
        def _optimize(self, node: OptimizeSpec, identity: Identification) -> Fit: ...
        def _predict(self, node: PredictSpec, model: Identification | Fit, excitation: ExcitationSpec) -> Temperatures: ...

@dataclass(frozen=True, slots=True, eq=False)
class _Stage:
    # A heterogeneous chain erases its intermediate types here. The start
    # and then signatures check the first input and every link.
    calculate: Callable[..., object]


@dataclass(frozen=True, slots=True)
class Plan[**P, R]:
    """A typed stage chain or a dependency graph of owned snapshot specs."""

    nodes: tuple[Node | _Stage, ...]
    _first: Callable[P, object] | None = field(init=False, default=None, repr=False, compare=False)
    _following: tuple[Callable[[object], object], ...] = field(init=False, default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        nodes = tuple(self.nodes)
        if nodes and isinstance(nodes[0], _Stage):
            stages = []
            for node in nodes:
                if not isinstance(node, _Stage) or not callable(node.calculate):
                    raise ValueError("a stage chain must contain only executable stages")
                stages.append(node.calculate)
            object.__setattr__(self, "_first", stages[0])
            object.__setattr__(self, "_following", tuple(stages[1:]))
        else:
            from ._evaluation_graph import _validate_plan

            _validate_plan(nodes)
        object.__setattr__(self, "nodes", nodes)

    @classmethod
    def start[**Q, S](cls, stage: Callable[Q, S]) -> Plan[Q, S]:
        """Create a stage chain with the input signature of its first stage."""
        return Plan((_Stage(stage),))

    def then[S](self, stage: Callable[[R], S]) -> Plan[P, S]:
        """Connect the previous stage's result to the next stage's input."""
        if not isinstance(self.nodes[0], _Stage):
            raise TypeError("then requires a stage chain")
        return Plan((*self.nodes, _Stage(stage)))


class Execution:
    """Execute typed stage chains and resolve run-local snapshot dependencies."""

    @staticmethod
    def run[**P, R](plan: Plan[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
        # start()/then() check the edges statically, and Plan validates the
        # schedule once. A chain has one consumer per edge and needs no cache.
        first = plan._first
        if first is None:
            raise TypeError("run requires a stage chain")
        if TYPE_CHECKING:
            result = first(*args, **kwargs)
        else:
            result = first(*args, **kwargs) if kwargs else first(*args)
        for step in plan._following:
            result = step(result)
        if TYPE_CHECKING:
            return cast(R, result)
        else:
            return result

    def __init__(self, plan: Plan[..., object]) -> None:
        if isinstance(plan.nodes[0], _Stage):
            raise TypeError("snapshot execution requires a graph of snapshot specs")
        from . import _evaluation_graph

        self._snapshot: _SnapshotRuntime = _evaluation_graph
        self._nodes = frozenset(cast("tuple[Node, ...]", plan.nodes))
        self._identified: dict[IdentifySpec, Identification] = {}
        self._optimized: dict[OptimizeSpec, Fit] = {}
        self._predictions: dict[PredictSpec, Temperatures] = {}
        self._excitations: dict[PredictSpec, ExcitationSpec] = {}

    def _require(self, node: Node, kind: type[Node]) -> None:
        if not isinstance(node, kind) or node not in self._nodes:
            raise ValueError("requested node has the wrong kind or is outside this plan")

    def identify(self, node: IdentifySpec) -> Identification:
        self._require(node, self._snapshot.Identify)
        if node not in self._identified:
            self._identified[node] = self._snapshot._identify(node)
        return self._identified[node]

    def optimize(self, node: OptimizeSpec) -> Fit:
        self._require(node, self._snapshot.Optimize)
        if node not in self._optimized:
            self._optimized[node] = self._snapshot._optimize(node, self.identify(node.identification))
        return self._optimized[node]

    def predict(self, node: PredictSpec) -> Temperatures:
        self._require(node, self._snapshot.Predict)
        if node not in self._predictions:
            dependency = node.model
            if isinstance(dependency, self._snapshot.Identify):
                model: Identification | Fit = self.identify(dependency)
            else:
                if TYPE_CHECKING:
                    dependency = cast(OptimizeSpec, dependency)
                model = self.optimize(dependency)
            self._predictions[node] = self._snapshot._predict(node, model, self._excitations.get(node, node.excitation))
        return self._predictions[node]

    def replace_excitation(self, node: PredictSpec, excitation: ExcitationSpec) -> None:
        self._require(node, self._snapshot.Predict)
        if not isinstance(excitation, self._snapshot.Excitation):
            raise ValueError("prediction requires an excitation")
        if self._excitations.get(node, node.excitation) is not excitation:
            self._excitations[node] = excitation
            self._predictions.pop(node, None)
