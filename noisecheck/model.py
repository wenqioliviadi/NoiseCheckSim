"""The internal model: what the parser produces and the simulator consumes.

A Model holds
  * the species (in order of first appearance) and which of them are boundary
    species (marked with $, their count never changes),
  * the reactions, each with its reactants, products and rate-constant name,
  * the initial molecule counts and the rate-constant values.

From these it derives the two things the Gillespie algorithm needs:
  * the stoichiometry matrix  (how much each reaction changes each species), and
  * the propensity of each reaction (how likely it is to fire right now).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# Kinds of mass-action propensity.  At most two reactant molecules are allowed,
# so these four cases cover every reaction.
ZERO_ORDER = 0   #  -> ...        propensity = k
FIRST_ORDER = 1  # A -> ...       propensity = k*A
BIMOLECULAR = 2  # A + B -> ...   propensity = k*A*B
DIMER = 3        # 2 A -> ...     propensity = k*A*(A-1)/2


@dataclass
class Reaction:
    name: str
    reactants: Dict[str, int]  # species -> stoichiometry
    products: Dict[str, int]
    rate: str                  # name of the rate constant
    line: int                  # line number in the model text (1-based)


@dataclass
class Event:
    """A one-off change during a run.

    trigger == "time":   fires when the clock reaches `threshold`
                         (written  at time > 20: A = 0).
    trigger == species:  fires the first time that species' count exceeds
                         `threshold` (written  at A > 150: k1 = 0).
    Each assignment sets a species count or a rate constant to a number or to
    the current value of another name.  Every event fires at most once.
    """
    name: str
    trigger: str
    threshold: float
    assignments: List[Tuple[str, Union[float, str]]]
    line: int

    @property
    def is_time_event(self) -> bool:
        return self.trigger == "time"

    def describe(self) -> str:
        rhs = ", ".join(f"{n} = {v if isinstance(v, str) else _num(v)}" for n, v in self.assignments)
        return f"at {self.trigger} > {_num(self.threshold)}: {rhs}"


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


@dataclass
class ParseMessage:
    line: int          # 0 means "not tied to one line"
    message: str

    def __str__(self) -> str:
        return f"Line {self.line}: {self.message}" if self.line else self.message


@dataclass
class Model:
    species: List[str]
    boundary: List[bool]
    reactions: List[Reaction]
    initial: Dict[str, int]
    rates: Dict[str, float]
    warnings: List[ParseMessage] = field(default_factory=list)
    events: List[Event] = field(default_factory=list)

    # ------------------------------------------------------------------ basics
    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def n_reactions(self) -> int:
        return len(self.reactions)

    def index(self, species: str) -> int:
        return self.species.index(species)

    def is_boundary(self, species: str) -> bool:
        return self.boundary[self.index(species)]

    def initial_vector(self) -> np.ndarray:
        return np.array([self.initial[s] for s in self.species], dtype=np.int64)

    def rate_vector(self) -> np.ndarray:
        """Rate-constant value for each reaction, in reaction order."""
        return np.array([self.rates[r.rate] for r in self.reactions], dtype=float)

    # ------------------------------------------------------ stoichiometry matrix
    def stoichiometry(self) -> np.ndarray:
        """Matrix with one row per species and one column per reaction.

        Entry [i, j] is how many molecules of species i reaction j adds
        (positive) or removes (negative) each time it fires.  Rows of boundary
        species are all zero, because their counts never change.
        """
        S = np.zeros((self.n_species, self.n_reactions), dtype=np.int64)
        for j, r in enumerate(self.reactions):
            for s, n in r.reactants.items():
                S[self.index(s), j] -= n
            for s, n in r.products.items():
                S[self.index(s), j] += n
        for i, b in enumerate(self.boundary):
            if b:
                S[i, :] = 0
        return S

    # -------------------------------------------------------------- propensities
    def propensity_spec(self):
        """For each reaction: (kind, first reactant index, second reactant index).

        Unused indices are -1.  The simulator uses this to compute propensities
        quickly without re-reading the reaction objects every step.
        """
        kinds, i1, i2 = [], [], []
        for r in self.reactions:
            items = list(r.reactants.items())
            n_molecules = sum(n for _, n in items)
            if n_molecules == 0:
                kinds.append(ZERO_ORDER); i1.append(-1); i2.append(-1)
            elif n_molecules == 1:
                kinds.append(FIRST_ORDER); i1.append(self.index(items[0][0])); i2.append(-1)
            elif len(items) == 1:  # one species, stoichiometry 2
                kinds.append(DIMER); i1.append(self.index(items[0][0])); i2.append(-1)
            else:
                kinds.append(BIMOLECULAR)
                i1.append(self.index(items[0][0])); i2.append(self.index(items[1][0]))
        return (np.array(kinds, dtype=np.int64), np.array(i1, dtype=np.int64),
                np.array(i2, dtype=np.int64))

    def propensities(self, counts) -> np.ndarray:
        """Mass-action propensity of every reaction for the given counts."""
        kinds, i1, i2 = self.propensity_spec()
        k = self.rate_vector()
        a = np.empty(self.n_reactions)
        for j in range(self.n_reactions):
            if kinds[j] == ZERO_ORDER:
                a[j] = k[j]
            elif kinds[j] == FIRST_ORDER:
                a[j] = k[j] * counts[i1[j]]
            elif kinds[j] == BIMOLECULAR:
                a[j] = k[j] * counts[i1[j]] * counts[i2[j]]
            else:
                a[j] = k[j] * counts[i1[j]] * (counts[i1[j]] - 1) / 2
        return a

    def propensity_formula(self, j: int, times: str = "·") -> str:
        """Human-readable propensity, e.g. 'k1·A·B' or 'k3·A·(A−1)/2'."""
        r = self.reactions[j]
        items = list(r.reactants.items())
        n_molecules = sum(n for _, n in items)
        if n_molecules == 0:
            return r.rate
        if n_molecules == 1:
            return f"{r.rate}{times}{items[0][0]}"
        if len(items) == 1:
            s = items[0][0]
            return f"{r.rate}{times}{s}{times}({s}-1)/2"
        return f"{r.rate}{times}{items[0][0]}{times}{items[1][0]}"

    # ---------------------------------------------------------------- overrides
    def with_overrides(self, overrides: Optional[Dict[str, float]]) -> "Model":
        """Copy of the model with some rate constants or initial counts changed.

        Used for 'what if' runs (e.g. a knockout with k1 = 0) without editing
        the model text.
        """
        if not overrides:
            return self
        initial = dict(self.initial)
        rates = dict(self.rates)
        for name, value in overrides.items():
            if name in initial:
                if value < 0 or float(value) != int(value):
                    raise ValueError(f"Initial amount of {name} must be a whole number >= 0, got {value}")
                initial[name] = int(value)
            elif name in rates:
                if value < 0:
                    raise ValueError(f"Rate constant {name} must be >= 0, got {value}")
                rates[name] = float(value)
            else:
                raise ValueError(f"'{name}' is not a species or rate constant in this model")
        return replace(self, initial=initial, rates=rates)

    # ------------------------------------------------------------------ summary
    def summary(self) -> str:
        lines = []
        sp = [("$" if b else "") + s for s, b in zip(self.species, self.boundary)]
        lines.append(f"{self.n_species} species: " + ", ".join(sp))
        lines.append(f"{self.n_reactions} reactions:")
        for j, r in enumerate(self.reactions):
            lhs = " + ".join((f"{n} " if n > 1 else "") + s for s, n in r.reactants.items()) or "(nothing)"
            rhs = " + ".join((f"{n} " if n > 1 else "") + s for s, n in r.products.items()) or "(nothing)"
            lines.append(f"  {r.name}: {lhs} -> {rhs}    propensity = {self.propensity_formula(j)}")
        if self.events:
            lines.append(f"{len(self.events)} events:")
            for e in self.events:
                lines.append(f"  {e.name}: {e.describe()}")
        return "\n".join(lines)


@dataclass
class ParseResult:
    model: Optional[Model]
    errors: List[ParseMessage]
    warnings: List[ParseMessage]

    @property
    def ok(self) -> bool:
        return self.model is not None and not self.errors
