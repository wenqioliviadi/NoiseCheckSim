"""Read a model written in the NoiseCheck language.

The language (a subset of Antimony) has one statement per line:

    # comment                         ignored, as are blank lines
    [name:] reactants -> products; k  a reaction with rate-constant name k
    name = number                     an initial count or a rate-constant value

A side of a reaction is empty or species joined by '+', each with an optional
whole-number stoichiometry and an optional '$' meaning "boundary species".

`parse(text)` never raises on bad input.  It returns a ParseResult whose
`errors` list says what is wrong and on which line, in plain language.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

from .model import Event, Model, ParseMessage, ParseResult, Reaction

NAME = r"[A-Za-z_][A-Za-z0-9_]*"
NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"

# Words reserved for events and checks; they cannot be used as names.
KEYWORDS = {"at", "time", "check", "over", "to", "with", "mean", "sd", "cv"}

MAX_REACTANT_MOLECULES = 2

_NAME_RE = re.compile(rf"^{NAME}$")
_REACTION_RE = re.compile(
    rf"^(?:(?P<name>{NAME})\s*:)?\s*(?P<lhs>[^;:]*?)\s*->\s*(?P<rhs>[^;]*?)\s*;\s*(?P<rate>[^;]*?)\s*;?\s*$"
)
_VALUE_RE = re.compile(rf"^(?P<name>{NAME})\s*=\s*(?P<value>{NUMBER})\s*;?\s*$")
_TERM_RE = re.compile(rf"^(?:(?P<stoich>\d+)\s*\*?\s*)?(?P<dollar>\$)?\s*(?P<name>{NAME})$")


def strip_comment(line: str) -> str:
    i = line.find("#")
    return line if i < 0 else line[:i]


def _parse_side(side: str, lineno: int, errors: List[ParseMessage],
                boundary_seen: Dict[str, int]) -> Optional[Dict[str, int]]:
    """Parse one side of a reaction into {species: stoichiometry}."""
    side = side.strip()
    if side == "":
        return {}
    result: Dict[str, int] = {}
    ok = True
    for term in side.split("+"):
        term = term.strip()
        m = _TERM_RE.match(term)
        if not m:
            if term == "":
                errors.append(ParseMessage(lineno, "There is a '+' with nothing on one side of it."))
            else:
                errors.append(ParseMessage(
                    lineno, f"Could not read '{term}' as a species. Write a name, optionally "
                            f"preceded by a whole number, e.g. 'A' or '2 A'."))
            ok = False
            continue
        name = m.group("name")
        if name in KEYWORDS:
            errors.append(ParseMessage(lineno, f"'{name}' is a reserved word and cannot be a species name."))
            ok = False
            continue
        n = int(m.group("stoich")) if m.group("stoich") else 1
        if n == 0:
            errors.append(ParseMessage(lineno, f"Stoichiometry of {name} is 0; leave the species out instead."))
            ok = False
            continue
        if m.group("dollar"):
            boundary_seen.setdefault(name, lineno)
        result[name] = result.get(name, 0) + n  # 'A + A' becomes '2 A'
    return result if ok else None


_EVENT_RE = re.compile(
    rf"^at\s*\(?\s*(?P<cond>{NAME})\s*>\s*(?P<thr>{NUMBER})\s*\)?\s*:\s*(?P<assign>.*?)\s*;?\s*$")
_ASSIGN_RE = re.compile(rf"^(?P<name>{NAME})\s*=\s*(?:(?P<num>{NUMBER})|(?P<ref>{NAME}))$")

_EVENT_HELP = ("Events look like  'at time > 20: A = 0'  or  'at A > 150: k1 = 0'  "
               "(several assignments separated by commas).")


def _parse_event(line: str, lineno: int, errors: List[ParseMessage]) -> Optional[Event]:
    m = _EVENT_RE.match(line)
    if not m:
        errors.append(ParseMessage(lineno, "Could not read this event. " + _EVENT_HELP))
        return None
    cond = m.group("cond")
    if cond in KEYWORDS and cond != "time":
        errors.append(ParseMessage(lineno, f"'{cond}' cannot be used in an event condition. " + _EVENT_HELP))
        return None
    assignments = []
    ok = True
    if not m.group("assign").strip():
        errors.append(ParseMessage(lineno, "This event does not change anything. " + _EVENT_HELP))
        return None
    for part in m.group("assign").split(","):
        a = _ASSIGN_RE.match(part.strip())
        if not a or a.group("name") in KEYWORDS or (a.group("ref") or "") in KEYWORDS:
            errors.append(ParseMessage(
                lineno, f"Could not read the assignment '{part.strip()}'. Write name = number "
                        f"or name = other_name, e.g. 'A = 0' or 'k1 = 0'."))
            ok = False
            continue
        rhs = float(a.group("num")) if a.group("num") is not None else a.group("ref")
        assignments.append((a.group("name"), rhs))
    if not ok:
        return None
    return Event(name="", trigger=cond, threshold=float(m.group("thr")),
                 assignments=assignments, line=lineno)


def parse(text: str) -> ParseResult:
    errors: List[ParseMessage] = []
    warnings: List[ParseMessage] = []

    reactions: List[Reaction] = []
    explicit_name: List[bool] = []
    values: Dict[str, Tuple[str, int]] = {}      # name -> (number text, line)
    boundary_seen: Dict[str, int] = {}           # species -> first line with $
    species_first_use: Dict[str, int] = {}
    rate_first_use: Dict[str, int] = {}
    species_order: List[str] = []
    bad_values = set()                           # names whose value line was unreadable
    raw_events: List[Event] = []

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = strip_comment(raw).strip()
        if not line:
            continue

        if "->" in line:
            m = _REACTION_RE.match(line)
            if not m:
                if ";" not in line:
                    msg = ("This reaction has no ';' and rate constant. Expected: "
                           "[name:] reactants -> products; rate_constant   e.g.  J1: A + B -> C; k1")
                else:
                    msg = ("Could not read this reaction. Expected: "
                           "[name:] reactants -> products; rate_constant   e.g.  J1: A + B -> C; k1")
                errors.append(ParseMessage(lineno, msg))
                continue
            rate = m.group("rate").strip()
            if not _NAME_RE.match(rate) or rate in KEYWORDS:
                errors.append(ParseMessage(
                    lineno, f"After ';' write just the name of a rate constant (e.g. k1), not '{rate}'. "
                            f"NoiseCheck uses mass action, so it writes the rate law for you."))
                continue
            lhs = _parse_side(m.group("lhs"), lineno, errors, boundary_seen)
            rhs = _parse_side(m.group("rhs"), lineno, errors, boundary_seen)
            if lhs is None or rhs is None:
                continue
            n_mol = sum(lhs.values())
            if n_mol > MAX_REACTANT_MOLECULES:
                errors.append(ParseMessage(
                    lineno, f"This reaction has {n_mol} reactant molecules; at most "
                            f"{MAX_REACTANT_MOLECULES} are allowed (e.g. 'A + B' or '2 A')."))
                continue
            name = m.group("name")
            if name in KEYWORDS:
                errors.append(ParseMessage(lineno, f"'{name}' is a reserved word and cannot be a reaction name."))
                continue
            for s in list(lhs) + list(rhs):
                if s not in species_first_use:
                    species_first_use[s] = lineno
                    species_order.append(s)
            rate_first_use.setdefault(rate, lineno)
            reactions.append(Reaction(name=name or "", reactants=lhs, products=rhs, rate=rate, line=lineno))
            explicit_name.append(name is not None)
            continue

        m = _VALUE_RE.match(line)
        if m:
            name = m.group("name")
            if name in KEYWORDS:
                errors.append(ParseMessage(lineno, f"'{name}' is a reserved word and cannot be given a value."))
                continue
            if name in values:
                errors.append(ParseMessage(
                    lineno, f"{name} is given a value twice (lines {values[name][1]} and {lineno})."))
                continue
            values[name] = (m.group("value"), lineno)
            continue

        first_word = line.split()[0]
        if first_word == "at" or line.startswith("at("):
            ev = _parse_event(line, lineno, errors)
            if ev is not None:
                raw_events.append(ev)
            continue
        if first_word == "check":
            errors.append(ParseMessage(lineno, "Behavior checks are not supported yet."))
            continue
        if "=" in line:
            # Remember the name so we don't also report it as missing.
            lhs_name = line.split("=", 1)[0].strip()
            if _NAME_RE.match(lhs_name):
                bad_values.add(lhs_name)
            errors.append(ParseMessage(
                lineno, "Could not read this value. Expected: name = number   e.g.  A = 100  or  k1 = 0.001"))
            continue
        errors.append(ParseMessage(
            lineno, "Not a reaction or a value. Reactions look like 'J1: A + B -> C; k1', "
                    "values look like 'A = 100'."))

    # ---------------------------------------------------------- reaction names
    used_names: Dict[str, int] = {}
    for idx, (r, explicit) in enumerate(zip(reactions, explicit_name)):
        if explicit:
            if r.name in used_names:
                errors.append(ParseMessage(
                    r.line, f"Reaction name {r.name} is already used on line {used_names[r.name]}."))
            used_names.setdefault(r.name, r.line)
    for idx, (r, explicit) in enumerate(zip(reactions, explicit_name)):
        if not explicit:
            auto = f"J{idx + 1}"
            if auto in used_names:
                errors.append(ParseMessage(
                    r.line, f"This unnamed reaction would be called {auto}, but line "
                            f"{used_names[auto]} already uses that name. Give this reaction a name."))
            r.name = auto
            used_names.setdefault(auto, r.line)

    # ----------------------------------------------------- names with two jobs
    species_set = set(species_order)
    rate_set = set(rate_first_use)
    for name in sorted(species_set & rate_set):
        errors.append(ParseMessage(
            rate_first_use[name], f"{name} is used both as a species (line {species_first_use[name]}) "
                                  f"and as a rate constant. Use different names."))
    for r in reactions:
        if r.name in species_set or r.name in rate_set:
            errors.append(ParseMessage(
                r.line, f"Reaction name {r.name} is also used as a species or rate constant. Use different names."))

    # ------------------------------------------------------------------ values
    initial: Dict[str, int] = {}
    rates: Dict[str, float] = {}
    for s in species_order:
        if s not in values:
            if s not in bad_values:
                errors.append(ParseMessage(
                    species_first_use[s], f"Missing value for {s}, used on line {species_first_use[s]}. "
                                          f"Add a line such as '{s} = 0'."))
            continue
        txt, vline = values[s]
        v = float(txt)
        if not math.isfinite(v):
            errors.append(ParseMessage(vline, f"The value of {s} ({txt}) is too large."))
        elif v < 0:
            errors.append(ParseMessage(vline, f"Initial amount of {s} is negative ({txt}); counts must be 0 or more."))
        elif v != int(v):
            errors.append(ParseMessage(
                vline, f"Initial amount of {s} must be a whole number of molecules, not {txt}."))
        else:
            initial[s] = int(v)
    for k in rate_first_use:
        if k not in values:
            if k not in bad_values:
                errors.append(ParseMessage(
                    rate_first_use[k], f"Missing value for {k}, used on line {rate_first_use[k]}. "
                                       f"Add a line such as '{k} = 0.1'."))
            continue
        txt, vline = values[k]
        v = float(txt)
        if not math.isfinite(v):
            errors.append(ParseMessage(vline, f"The value of {k} ({txt}) is too large."))
        elif v < 0:
            errors.append(ParseMessage(vline, f"Rate constant {k} is negative ({txt}); it must be 0 or more."))
        else:
            rates[k] = v
    for name, (txt, vline) in values.items():
        if name not in species_set and name not in rate_set:
            warnings.append(ParseMessage(
                vline, f"{name} is given a value but is not used in any reaction, so it is ignored."))

    # ------------------------------------------------------------------ events
    for n, ev in enumerate(raw_events, start=1):
        ev.name = f"E{n}"
        if not ev.is_time_event and ev.trigger not in species_set:
            errors.append(ParseMessage(
                ev.line, f"The event condition must be about time or a species; "
                         f"'{ev.trigger}' is not a species in any reaction."))
        for target, rhs in ev.assignments:
            if target not in species_set and target not in rate_set:
                errors.append(ParseMessage(
                    ev.line, f"The event sets '{target}', which is not a species or rate constant "
                             f"used in any reaction."))
                continue
            if isinstance(rhs, str):
                if rhs not in species_set and rhs not in rate_set:
                    errors.append(ParseMessage(
                        ev.line, f"'{rhs}' is not a species or rate constant used in any reaction."))
            elif not math.isfinite(rhs):
                errors.append(ParseMessage(ev.line, f"The value given to {target} is too large."))
            elif rhs < 0:
                errors.append(ParseMessage(ev.line, f"The event sets {target} to a negative value."))
            elif target in species_set and rhs != int(rhs):
                errors.append(ParseMessage(
                    ev.line, f"The event sets {target} to {rhs}, but counts must be whole numbers."))

    if not reactions and not errors:
        errors.append(ParseMessage(0, "The model has no reactions."))

    errors.sort(key=lambda e: e.line)
    if errors:
        return ParseResult(model=None, errors=errors, warnings=warnings)

    for r in reactions:
        if not r.reactants and not r.products:
            warnings.append(ParseMessage(r.line, f"Reaction {r.name} has nothing on either side and does nothing."))

    boundary = [s in boundary_seen for s in species_order]
    model = Model(species=species_order, boundary=boundary, reactions=reactions,
                  initial=initial, rates=rates, warnings=warnings, events=raw_events)
    return ParseResult(model=model, errors=[], warnings=warnings)


def parse_file(path: str) -> ParseResult:
    with open(path, encoding="utf-8") as f:
        return parse(f.read())


def load(text: str) -> Model:
    """Parse and return the model, or raise ValueError listing every error."""
    res = parse(text)
    if not res.ok:
        raise ValueError("The model has errors:\n" + "\n".join(str(e) for e in res.errors))
    return res.model
