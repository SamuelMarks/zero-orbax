"""Explicit typeclass witnesses, Monoid folds, PyTree merges, and ProvenGraph IR verification."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from ml_switcheroo_ir import (
    ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    FrozenLogicalGraph,
    LogicalGraph,
    ProvenGraph,
    SchemaValidationBatchError,
    ShardingValidationBatchError,
    freeze_graph,
    prove_acyclic_sorted,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)
from ml_switcheroo_types import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    INT_EQ,
    INT_ORD,
    SHARDING_LATTICE,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    AcyclicAndSchemaPhase,
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    Eq,
    Err,
    GraphCycleDiagnosticError,
    HashableWitness,
    Invalid,
    Monoid,
    NodeId,
    Ok,
    Ord,
    Ordering,
    Pretty,
    PyTreeNodeTypeclass,
    Result,
    Semigroup,
    ShardingLatticeElem,
    TreeDef,
    frozenset_union_monoid,
    tuple_eq,
    tuple_monoid,
    tuple_ord,
)

from zero_orbax._algebra.errors import (
    IrUpstreamDomainFault,
    TreeMergeDomainFault,
    ZeroOrbaxDomainError,
)
from zero_orbax._algebra.records import OrbaxDevice, SerializedArray
from zero_orbax.types import PyTree, is_pytree_dict

_T = TypeVar("_T")
_M = TypeVar("_M")


def _compare_orbax_devices(lhs: OrbaxDevice, rhs: OrbaxDevice) -> Ordering:
    """Compare two ``OrbaxDevice`` descriptors lexicographically by ``(platform, id)``.

    Args:
        lhs: Left-hand ``OrbaxDevice``.
        rhs: Right-hand ``OrbaxDevice``.

    Returns:
        Ordering: ``Ordering.LT``, ``Ordering.EQ``, or ``Ordering.GT``.
    """
    key_l = (lhs.platform, lhs.id)
    key_r = (rhs.platform, rhs.id)
    if key_l < key_r:
        return Ordering.LT
    if key_l > key_r:
        return Ordering.GT
    return Ordering.EQ


ORBAX_DEVICE_EQ: Eq[OrbaxDevice] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ORBAX_DEVICE_HASH: HashableWitness[OrbaxDevice] = HashableWitness(
    eq_witness=ORBAX_DEVICE_EQ,
    hash_value=hash,
)
ORBAX_DEVICE_ORD: Ord[OrbaxDevice] = Ord(
    eq_witness=ORBAX_DEVICE_EQ,
    compare=_compare_orbax_devices,
)
ORBAX_DEVICE_PRETTY: Pretty[OrbaxDevice] = Pretty(render=repr)

SHAPE_TUPLE_EQ: Eq[tuple[int, ...]] = tuple_eq(INT_EQ)
SHAPE_TUPLE_ORD: Ord[tuple[int, ...]] = tuple_ord(INT_ORD)

SERIALIZED_ARRAY_EQ: Eq[SerializedArray] = Eq(
    eq=lambda lhs, rhs: bool(
        SHAPE_TUPLE_EQ.eq(lhs.shape, rhs.shape)
        and lhs.dtype == rhs.dtype
        and lhs.tolist() == rhs.tolist()
    )
)
SERIALIZED_ARRAY_HASH: HashableWitness[SerializedArray] = HashableWitness(
    eq_witness=SERIALIZED_ARRAY_EQ,
    hash_value=hash,
)
SERIALIZED_ARRAY_PRETTY: Pretty[SerializedArray] = Pretty(render=repr)

PROTECTED_STEPS_MONOID: Monoid[frozenset[int]] = frozenset_union_monoid()
DIAGNOSTIC_TUPLE_MONOID: Monoid[tuple[str, ...]] = tuple_monoid()


def _deep_merge_two_dicts(
    lhs: dict[str, PyTree],
    rhs: dict[str, PyTree],
) -> dict[str, PyTree]:
    """Associatively deep-merge two string-keyed PyTree dictionaries with right-biased leaf override.

    Args:
        lhs: Left PyTree dictionary.
        rhs: Right PyTree dictionary overriding non-dict collisions.

    Returns:
        dict[str, PyTree]: Fresh deeply merged PyTree dictionary.
    """
    merged: dict[str, PyTree] = dict(lhs)
    for k, rhs_val in rhs.items():
        lhs_val = merged.get(k)
        if is_pytree_dict(lhs_val) and is_pytree_dict(rhs_val):
            merged[k] = _deep_merge_two_dicts(lhs_val, rhs_val)
        else:
            merged[k] = rhs_val
    return merged


PYTREE_DICT_MERGE_SEMIGROUP: Semigroup[dict[str, PyTree]] = Semigroup(combine=_deep_merge_two_dicts)
PYTREE_DICT_MERGE_MONOID: Monoid[dict[str, PyTree]] = Monoid(
    semigroup=PYTREE_DICT_MERGE_SEMIGROUP,
    empty=dict,
)


def merge_trees_result(
    trees: Sequence[PyTree],
    target: dict[str, PyTree] | None = None,
) -> Result[ZeroOrbaxDomainError, dict[str, PyTree]]:
    """Deeply merge ``trees`` from left to right via ``PYTREE_DICT_MERGE_MONOID`` over ``Result``.

    Args:
        trees: Sequence of PyTree dictionaries to merge.
        target: Optional initial dictionary seeding the merge when ``trees`` is non-empty.

    Returns:
        Result[ZeroOrbaxDomainError, dict[str, PyTree]]: ``Ok`` merged dict or ``Err(TreeMergeDomainFault)``.
    """
    if not trees:
        return Ok(PYTREE_DICT_MERGE_MONOID.empty())
    validated: list[dict[str, PyTree]] = []
    if target is not None:
        validated.append(dict(target))
    for item in trees:
        if not is_pytree_dict(item):
            return Err(
                TreeMergeDomainFault(
                    actual_type=type(item).__name__,
                    detail="Expected PyTree dicts",
                )
            )
        validated.append(item)
    return Ok(PYTREE_DICT_MERGE_MONOID.mconcat(validated))


def orbax_pytree_fold_map(
    leaves: Sequence[_T],
    monoid: Monoid[_M],
    project: Callable[[_T], _M],
) -> _M:
    """Fold a sequence of PyTree leaves through a ``Monoid[_M]`` algebraic dictionary.

    Args:
        leaves: Ordered sequence of PyTree leaf values.
        monoid: Target ``Monoid[_M]`` witness.
        project: Projection mapping each leaf ``_T`` into ``_M``.

    Returns:
        _M: Monoidally accumulated result across ``leaves``.
    """
    return monoid.mconcat(project(leaf) for leaf in leaves)


def orbax_pytree_all(
    leaves: Sequence[_T],
    predicate: Callable[[_T], bool],
) -> bool:
    """Evaluate universal quantification across ``leaves`` via ``BOOL_ALL_MONOID``.

    Args:
        leaves: Ordered sequence of PyTree leaf values.
        predicate: Boolean predicate evaluated on each leaf.

    Returns:
        bool: ``True`` if ``predicate(leaf)`` holds for every leaf.
    """
    return orbax_pytree_fold_map(leaves, BOOL_ALL_MONOID, predicate)


def orbax_pytree_any(
    leaves: Sequence[_T],
    predicate: Callable[[_T], bool],
) -> bool:
    """Evaluate existential quantification across ``leaves`` via ``BOOL_ANY_MONOID``.

    Args:
        leaves: Ordered sequence of PyTree leaf values.
        predicate: Boolean predicate evaluated on each leaf.

    Returns:
        bool: ``True`` if ``predicate(leaf)`` holds for at least one leaf.
    """
    return orbax_pytree_fold_map(leaves, BOOL_ANY_MONOID, predicate)


def prove_orbax_graph_acyclic(
    graph: LogicalGraph,
) -> Result[ZeroOrbaxDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Prove that ``graph`` is a topologically sorted DAG, returning ``ProvenGraph[AcyclicSortedPhase]``.

    Args:
        graph: Candidate ``LogicalGraph`` to prove acyclic.

    Returns:
        Result[ZeroOrbaxDomainError, ProvenGraph[AcyclicSortedPhase]]: ``Ok`` proof or ``Err``.
    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        cycle_nodes = tuple(NodeId(nid) for nid in graph.nodes)
        return Err(
            IrUpstreamDomainFault(
                GraphCycleDiagnosticError(
                    cycle_nodes=cycle_nodes,
                    message=str(acyclic_res.error),
                )
            )
        )
    return Ok(acyclic_res.value)


def optimize_proven_orbax_graph(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> ProvenGraph[AcyclicSortedPhase]:
    """Apply ``ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE`` (shape/const prop + CSE + DCE) to ``proven``.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        ProvenGraph[AcyclicSortedPhase]: Optimized acyclic graph proof witness.
    """
    return ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE.apply_acyclic(proven)


def upgrade_orbax_graph_schema(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> Result[ZeroOrbaxDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
    """Upgrade ``ProvenGraph[AcyclicSortedPhase]`` to cumulative ``ProvenGraph[AcyclicAndSchemaPhase]``.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        Result[ZeroOrbaxDomainError, ProvenGraph[AcyclicAndSchemaPhase]]: ``Ok`` proof or ``Err``.
    """
    schema_val = upgrade_to_schema_valid(proven)
    if isinstance(schema_val, Invalid):
        return Err(IrUpstreamDomainFault(SchemaValidationBatchError(diagnostics=schema_val.errors)))
    return Ok(schema_val.value)


def upgrade_orbax_graph_sharding(
    proven: ProvenGraph[AcyclicAndSchemaPhase],
) -> Result[ZeroOrbaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Upgrade ``ProvenGraph[AcyclicAndSchemaPhase]`` to ``ProvenGraph[AcyclicSchemaShardingPhase]``.

    Args:
        proven: Acyclic and schema-valid graph proof witness.

    Returns:
        Result[ZeroOrbaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]: ``Ok`` proof or ``Err``.
    """
    sharding_val = upgrade_to_sharding_valid(proven)
    if isinstance(sharding_val, Invalid):
        return Err(
            IrUpstreamDomainFault(ShardingValidationBatchError(diagnostics=sharding_val.errors))
        )
    return Ok(sharding_val.value)


def compile_verified_orbax_graph(
    graph: LogicalGraph,
) -> Result[ZeroOrbaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Execute acyclic proof, canonical optimization, schema validation, and sharding validation.

    Args:
        graph: Candidate ``LogicalGraph`` to verify and optimize.

    Returns:
        Result[ZeroOrbaxDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]: ``Ok`` proof or ``Err``.
    """
    acyclic_res = prove_orbax_graph_acyclic(graph)
    if isinstance(acyclic_res, Err):
        return acyclic_res
    optimized = optimize_proven_orbax_graph(acyclic_res.value)
    schema_res = upgrade_orbax_graph_schema(optimized)
    if isinstance(schema_res, Err):
        return schema_res
    return upgrade_orbax_graph_sharding(schema_res.value)


def freeze_orbax_graph(graph: LogicalGraph) -> FrozenLogicalGraph:
    """Freeze a mutable ``LogicalGraph`` into an immutable, hashable ``FrozenLogicalGraph``.

    Args:
        graph: Mutable ``LogicalGraph`` instance.

    Returns:
        FrozenLogicalGraph: Immutable ``FrozenLogicalGraph`` supporting ``FROZEN_LOGICAL_GRAPH_EQ``.
    """
    return freeze_graph(graph)


__all__ = [
    "AcyclicAndSchemaPhase",
    "AcyclicSchemaShardingPhase",
    "AcyclicSortedPhase",
    "BOOL_ALL_MONOID",
    "BOOL_ANY_MONOID",
    "DIAGNOSTIC_TUPLE_MONOID",
    "FROZEN_LOGICAL_GRAPH_EQ",
    "FROZEN_LOGICAL_GRAPH_HASH",
    "FrozenLogicalGraph",
    "ORBAX_DEVICE_EQ",
    "ORBAX_DEVICE_HASH",
    "ORBAX_DEVICE_ORD",
    "ORBAX_DEVICE_PRETTY",
    "PROTECTED_STEPS_MONOID",
    "PYTREE_DICT_MERGE_MONOID",
    "PYTREE_DICT_MERGE_SEMIGROUP",
    "ProvenGraph",
    "PyTreeNodeTypeclass",
    "SERIALIZED_ARRAY_EQ",
    "SERIALIZED_ARRAY_HASH",
    "SERIALIZED_ARRAY_PRETTY",
    "SHAPE_TUPLE_EQ",
    "SHAPE_TUPLE_ORD",
    "SHARDING_LATTICE",
    "ShardingLatticeElem",
    "TREE_DEF_EQ",
    "TREE_DEF_HASH",
    "TREE_DEF_PRETTY",
    "TreeDef",
    "compile_verified_orbax_graph",
    "freeze_orbax_graph",
    "merge_trees_result",
    "optimize_proven_orbax_graph",
    "orbax_pytree_all",
    "orbax_pytree_any",
    "orbax_pytree_fold_map",
    "prove_orbax_graph_acyclic",
    "tuple_eq",
    "tuple_ord",
    "upgrade_orbax_graph_schema",
    "upgrade_orbax_graph_sharding",
]
