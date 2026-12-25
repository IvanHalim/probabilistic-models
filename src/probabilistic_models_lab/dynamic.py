"""Compile a small two-slice dynamic Bayesian network into a joint-state chain."""

from itertools import product

import numpy as np

from .discrete import BayesNet, Factor, binary, eliminate
from .markov import forward_backward, viterbi


class TwoSlice:
    """A finite dynamic network with conditionally independent observation leaves.

    Prefix a parent with '-' to refer to its value at the preceding time.
    The state order follows the initial network's topological ordering.
    """

    def __init__(self, initial, transition, sensors, max_states=256):
        self.prior = BayesNet(initial)
        self.names = tuple(t.scope[-1] for t in self.prior.tables)
        if any(name.startswith("-") or "@" in name for name in self.names):
            raise ValueError("State names cannot start with '-' or contain '@'")
        sizes = self.prior.sizes
        self.transitions = tuple(transition)
        self.sensors = tuple(sensors)
        if {t.scope[-1] for t in self.transitions} != set(self.names):
            raise ValueError("Provide one transition for each hidden variable")
        # Temporary uniform roots let us validate inter-slice parent references.
        roots = [Factor("-" + name, np.ones(k) / k) for name, k in sizes.items()]
        graph = BayesNet([*roots, *self.transitions])
        if any(graph.sizes[name] != k for name, k in sizes.items()):
            raise ValueError("State cardinalities must stay constant")
        BayesNet([*self.prior.tables, *self.sensors])
        for sensor in self.sensors:
            if (
                not set(sensor.scope[:-1]) <= set(self.names)
                or "@" in sensor.scope[-1]
                or sensor.scope[-1].startswith("-")
            ):
                raise ValueError("Sensors must be separate children of current states")
        self.readings = {s.scope[-1]: s for s in self.sensors}
        shape = tuple(sizes[n] for n in self.names)
        if np.prod(shape, dtype=object) > max_states:
            raise ValueError("Too many joint states for dense compilation")
        self.states = np.array(list(product(*(range(k) for k in shape))), dtype=int)
        self.initial = self.prior.query(self.names).posterior.values.ravel()
        rows = []
        for state in self.states:
            previous = {"-" + n: v for n, v in zip(self.names, state, strict=True)}
            rows.append(eliminate(graph.tables, self.names, previous).posterior.values.ravel())
        self.transition = np.stack(rows)
        self.likelihoods = {}
        for name, sensor in self.readings.items():
            parents = tuple(self.states[:, self.names.index(p)] for p in sensor.scope[:-1])
            table = sensor.log_values[parents]
            self.likelihoods[name] = np.broadcast_to(table, (len(self.states), table.shape[-1]))

    def log_evidence(self, readings):
        """Each row is a mapping of available sensor names to states. Omit missing sensors."""
        out = np.zeros((len(readings), len(self.states)))
        for t, row in enumerate(readings):
            for name, value in row.items():
                if name not in self.likelihoods:
                    raise ValueError(f"Unknown sensor {name}")
                a = self.likelihoods[name]
                if not isinstance(value, (int, np.integer)) or not 0 <= value < a.shape[1]:
                    raise ValueError(f"Invalid observation for {name}")
                out[t] += a[:, value]
        return out

    def infer(self, readings):
        return forward_backward(self.initial, self.transition, self.log_evidence(readings))

    def decode(self, readings):
        path, score = viterbi(self.initial, self.transition, self.log_evidence(readings))
        return self.states[path], score

    def marginal(self, probabilities, variable):
        """Sum joint-state probabilities over all other variables."""
        axis = self.names.index(variable)
        mask = self.states[:, axis, None] == np.arange(self.prior.sizes[variable])
        return np.asarray(probabilities) @ mask

    def unroll(self, length):
        """Expose a full DAG for verifying short sequences via variable elimination."""
        if length < 1:
            raise ValueError("length must be positive")
        tables = []
        for t in range(length):
            nodes = self.prior.tables if t == 0 else self.transitions
            for table in (*nodes, *self.sensors):
                scope = [
                    f"{name[1:]}@{t - 1}" if name.startswith("-") else f"{name}@{t}"
                    for name in table.scope
                ]
                tables.append(Factor(scope, table.log_values, log=True))
        return BayesNet(tables)


def service_dbn():
    """A persistent link fault can add load through retries at the next tick."""
    return TwoSlice(
        initial=[binary("load", 0.12), binary("network", 0.08)],
        transition=[
            binary(("-load", "-network", "load"), [[0.05, 0.32], [0.84, 0.93]]),
            binary(("-network", "network"), [0.04, 0.82]),
        ],
        sensors=[
            binary(("load", "network", "slow"), [[0.01, 0.80], [0.72, 0.98]]),
            binary(("network", "timeout"), [0.03, 0.85]),
        ],
    )
