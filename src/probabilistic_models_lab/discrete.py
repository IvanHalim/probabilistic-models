"""Named finite factors and exact sum-product inference in log space."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import prod

import numpy as np
from scipy.special import logsumexp


def _names(names):
    result = (names,) if isinstance(names, str) else tuple(names)
    if len(set(result)) != len(result) or any(not isinstance(s, str) or not s for s in result):
        raise ValueError("Use unique, nonempty variable names")
    return result


def _check_state(name, value, size):
    if not isinstance(value, (int, np.integer)) or not 0 <= value < size:
        raise ValueError(f"{name} must be an integer in [0, {size})")


class Factor:
    """One named axis per variable, with state indices starting at zero.

    Factor(("rain", "wet"), table) has rows for rain and columns for wet.
    Values may be unnormalized and zero is allowed.
    """

    def __init__(self, scope, values, *, log=False):
        self.scope = _names(scope)
        a = np.array(values, dtype=float, copy=True)
        if a.ndim != len(self.scope) or not a.size:
            raise ValueError("The table needs one nonempty axis per variable")
        if log:
            if np.isnan(a).any() or np.isposinf(a).any():
                raise ValueError("Invalid log weight")
        else:
            if np.any(a < 0) or not np.isfinite(a).all():
                raise ValueError("Weights must be finite and nonnegative")
            with np.errstate(divide="ignore"):
                a = np.log(a)
        a.setflags(write=False)
        self.log_values = a

    @property
    def values(self):
        return np.exp(self.log_values)

    @property
    def sizes(self):
        return dict(zip(self.scope, self.log_values.shape, strict=True))

    def restrict(self, evidence: Mapping[str, int]):
        """Slice observed axes. Other factors may use the remaining evidence keys."""
        indices = []
        remaining = []
        for name, size in self.sizes.items():
            if name in evidence:
                _check_state(name, evidence[name], size)
                indices.append(int(evidence[name]))
            else:
                indices.append(slice(None))
                remaining.append(name)
        return Factor(remaining, self.log_values[tuple(indices)], log=True)

    def _align(self, target):
        permutation = [self.scope.index(s) for s in target if s in self.scope]
        shape = [self.sizes.get(s, 1) for s in target]
        return self.log_values.transpose(permutation).reshape(shape)

    def __mul__(self, other):
        if not isinstance(other, Factor):
            return NotImplemented
        scope = tuple(cardinalities([self, other]))
        return Factor(scope, self._align(scope) + other._align(scope), log=True)

    def sum_out(self, variable: str):
        axis = self.scope.index(variable)
        scope = [name for name in self.scope if name != variable]
        return Factor(scope, logsumexp(self.log_values, axis=axis), log=True)

    def reorder(self, scope):
        scope = _names(scope)
        if set(scope) != set(self.scope):
            raise ValueError("Expected a permutation of the factor scope")
        return Factor(scope, self._align(scope), log=True)


def cardinalities(factors: Iterable[Factor]) -> dict[str, int]:
    sizes = {}
    for factor in factors:
        for name, size in factor.sizes.items():
            if sizes.setdefault(name, size) != size:
                raise ValueError(f"Inconsistent number of states for {name}")
    return sizes


def _join(factors, max_cells):
    size = prod(cardinalities(factors).values())
    if size > max_cells:
        raise MemoryError(f"Joining {size:,} cells exceeds the {max_cells:,} cell limit")
    result = Factor((), 1.0)
    for factor in factors:
        result = result * factor
    return result


def _min_fill(factors, hidden):
    """Choose the variable creating the fewest new neighbor-to-neighbor edges."""
    neighbors = {name: set() for name in cardinalities(factors)}
    for factor in factors:
        for left, right in combinations(factor.scope, 2):
            neighbors[left].add(right)
            neighbors[right].add(left)

    def cost(name):
        missing = sum(b not in neighbors[a] for a, b in combinations(neighbors[name], 2))
        return missing, len(neighbors[name]), name

    return min(hidden, key=cost)


@dataclass(frozen=True)
class Step:
    variable: str
    joined_scope: tuple[str, ...]
    cells: int


@dataclass(frozen=True)
class Inference:
    posterior: Factor
    log_mass: float
    steps: tuple[Step, ...]

    @property
    def peak_cells(self):
        return max([self.posterior.log_values.size, *(s.cells for s in self.steps)])


def eliminate(
    factors: Iterable[Factor],
    query: Sequence[str] | str,
    evidence: Mapping[str, int] | None = None,
    order: Sequence[str] | None = None,
    max_cells: int = 2_000_000,
) -> Inference:
    """Return normalized marginals and log total weight of the evidence slice.

    For Bayesian networks log_mass is log P(evidence). For unnormalized
    potentials it is the log of the restricted partition sum. An empty query
    computes just that quantity. A custom order must list all hidden variables.
    """
    query = _names(query)
    evidence = {} if evidence is None else dict(evidence)
    factors = list(factors)
    sizes = cardinalities(factors)
    if not factors or not set(query).union(evidence) <= sizes.keys():
        raise ValueError("Expected a nonempty model and known variables")
    if set(query).intersection(evidence):
        raise ValueError("Query and evidence must be disjoint")
    work = [f.restrict(evidence) for f in factors]
    hidden = set(sizes).difference(query, evidence)
    if order is not None:
        order = _names(order)
        if set(order) != hidden:
            raise ValueError("The order must contain each hidden variable once")
    trace = []
    while hidden:
        var = _min_fill(work, hidden) if order is None else order[len(trace)]
        selected = [f for f in work if var in f.scope]
        work = [f for f in work if var not in f.scope]
        joined = _join(selected, max_cells)
        trace.append(Step(var, joined.scope, joined.log_values.size))
        work.append(joined.sum_out(var))
        hidden.remove(var)
    result = _join(work, max_cells).reorder(query)
    total = float(logsumexp(result.log_values))
    if not np.isfinite(total):
        raise ValueError("Evidence has zero mass under this model")
    posterior = Factor(query, result.log_values - total, log=True)
    return Inference(posterior, total, tuple(trace))


class BayesNet:
    """A DAG of conditional tables with the child on each final axis."""

    def __init__(self, tables: Iterable[Factor]):
        self.tables = tuple(tables)
        if not self.tables or any(not t.scope for t in self.tables):
            raise ValueError("Every conditional table needs a child variable")
        self.sizes = cardinalities(self.tables)
        children = [t.scope[-1] for t in self.tables]
        if len(set(children)) != len(children) or set(children) != set(self.sizes):
            raise ValueError("Provide exactly one table per variable")
        for t in self.tables:
            if not np.allclose(logsumexp(t.log_values, axis=-1), 0, atol=1e-10):
                raise ValueError(f"Rows for {t.scope[-1]} must sum to 1")
        ordered = []
        done = set()
        while len(ordered) < len(children):
            ready = [
                t for t in self.tables if t.scope[-1] not in done and set(t.scope[:-1]) <= done
            ]
            if not ready:
                raise ValueError("Conditional tables form a directed cycle")
            ordered.extend(ready)
            done.update(t.scope[-1] for t in ready)
        self.tables = tuple(ordered)

    def query(self, variables, evidence=None, **kwargs):
        return eliminate(self.tables, variables, evidence, **kwargs)

    def intervene(self, assignments: Mapping[str, int]):
        """Replace specified mechanisms by point masses under a causal interpretation."""
        if not set(assignments) <= self.sizes.keys():
            raise ValueError("Unknown intervention variable")
        tables = []
        for table in self.tables:
            name = table.scope[-1]
            if name in assignments:
                size = self.sizes[name]
                value = assignments[name]
                _check_state(name, value, size)
                table = Factor(name, np.arange(size) == value)
            tables.append(table)
        return BayesNet(tables)

    def sample(self, count: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Ancestral sampling, one vector per node."""
        if count < 1:
            raise ValueError("count must be positive")
        data = {}
        for table in self.tables:
            parents = tuple(data[p] for p in table.scope[:-1])
            probabilities = table.values[parents]
            cdf = np.cumsum(probabilities, axis=-1)[..., :-1]
            data[table.scope[-1]] = (rng.random((count, 1)) >= cdf).sum(-1)
        return data


def binary(scope, positive):
    """Construct a conditional table from P(child = 1 | parents)."""
    p = np.array(positive, dtype=float)
    return Factor(scope, np.stack((1 - p, p), axis=-1))


def incident_network():
    """A fictional latency incident with two independent possible causes."""
    return BayesNet(
        [
            binary("load", 0.12),
            binary("network", 0.08),
            binary(("load", "network", "slow"), [[0.01, 0.80], [0.72, 0.98]]),
            binary(("slow", "retry"), [0.02, 0.70]),
            binary(("network", "timeout"), [0.03, 0.85]),
        ]
    )
