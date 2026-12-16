"""Row-wise matrix generation rules (Carpenter, Just & Shell, 1990)."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from matrixgen.config import (
    ALLOWED_PROGRESSION_STEPS,
    ARITHMETIC_OPERATORS,
    DISTRIBUTION_SUBSET_SIZE,
    GRID_ROWS,
    MIN_DISTINCT_ROWS_FOR_CONSTANT,
    ORIENTATIONS,
    PARTIAL_ROW_LENGTH,
    ROW_LENGTH,
    RULE_WEIGHTS,
    AttributeKind,
    AttributeName,
    AttributeSpec,
    AttributeValue,
    RuleType,
    get_attribute_spec,
    in_domain,
)

RowTriple = tuple[AttributeValue, AttributeValue, AttributeValue]
MatrixValues = tuple[RowTriple, RowTriple, RowTriple]


def _check_domain(domain: Sequence[AttributeValue]) -> tuple[AttributeValue, ...]:
    if not domain:
        raise ValueError("Domain cannot be empty.")
    if any(isinstance(v, bool) for v in domain):
        raise ValueError("Domain cannot contain boolean values.")
    if len({(type(v), v) for v in domain}) != len(domain):
        raise ValueError(f"Domain contains duplicates: {domain!r}")
    return tuple(domain)


def _index_in_domain(value: AttributeValue, domain: Sequence[AttributeValue]) -> int | None:
    for idx, item in enumerate(domain):
        if type(value) is type(item) and value == item:
            return idx
    return None


def _no_bools(values: Sequence[AttributeValue]) -> bool:
    return not any(isinstance(v, bool) for v in values)


class Rule(ABC):
    """Base class for row-wise rules applied to a single attribute."""

    @property
    @abstractmethod
    def rule_type(self) -> RuleType: ...

    @property
    def weight(self) -> float:
        return RULE_WEIGHTS[self.rule_type]

    def params(self) -> dict[str, Any]:
        return {}

    @abstractmethod
    def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool: ...

    @abstractmethod
    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple: ...

    @abstractmethod
    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool: ...

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        return (
            self.generate_row_values(rng, domain),
            self.generate_row_values(rng, domain),
            self.generate_row_values(rng, domain),
        )

    @abstractmethod
    def consistent_matrix(
        self,
        rows: Sequence[Sequence[AttributeValue]],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool: ...


class ConstantInRow(Rule):
    """Same value across each row, varying between rows."""

    @property
    def rule_type(self) -> RuleType:
        return RuleType.CONSTANT_IN_ROW

    def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool:
        return len(get_attribute_spec(attribute).domain) >= MIN_DISTINCT_ROWS_FOR_CONSTANT

    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        clean = _check_domain(domain)
        val = rng.choice(clean)
        return (val, val, val)

    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(row_values) != ROW_LENGTH or not _no_bools(row_values):
            return False
        if domain is not None:
            clean = _check_domain(domain)
            if not all(in_domain(v, clean) for v in row_values):
                return False
        v0, v1, v2 = row_values[0], row_values[1], row_values[2]
        return type(v0) is type(v1) is type(v2) and v0 == v1 == v2

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        clean = _check_domain(domain)
        if len(clean) < MIN_DISTINCT_ROWS_FOR_CONSTANT:
            raise ValueError(f"ConstantInRow needs at least 2 domain values, got {len(clean)}.")
        if len(clean) >= GRID_ROWS:
            chosen = rng.sample(list(clean), GRID_ROWS)
        else:
            a, b = clean[0], clean[1]
            dup = rng.choice((a, b))
            other = b if (type(dup) is type(a) and dup == a) else a
            chosen = [dup, dup, other]
            rng.shuffle(chosen)
        return (
            (chosen[0], chosen[0], chosen[0]),
            (chosen[1], chosen[1], chosen[1]),
            (chosen[2], chosen[2], chosen[2]),
        )

    def consistent_matrix(
        self,
        rows: Sequence[Sequence[AttributeValue]],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(rows) != GRID_ROWS:
            return False
        clean = _check_domain(domain) if domain is not None else None
        if not self.consistent(rows[0], clean) or not self.consistent(rows[1], clean):
            return False

        last = rows[2]
        if len(last) == ROW_LENGTH:
            if not self.consistent(last, clean):
                return False
        elif len(last) == PARTIAL_ROW_LENGTH:
            if not _no_bools(last):
                return False
            if clean is not None and not all(in_domain(v, clean) for v in last):
                return False
            if not (type(last[0]) is type(last[1]) and last[0] == last[1]):
                return False
        else:
            return False

        return len({(type(r[0]), r[0]) for r in rows}) >= MIN_DISTINCT_ROWS_FOR_CONSTANT


class QuantitativeProgression(Rule):
    """Fixed step along an ordinal domain without wrapping at the ends."""

    def __init__(
        self,
        step: int | None = None,
        domain: Sequence[AttributeValue] | None = None,
    ) -> None:
        if step is not None and (isinstance(step, bool) or step not in ALLOWED_PROGRESSION_STEPS):
            raise ValueError(f"Invalid progression step {step!r}.")
        self._step = step
        self._domain = _check_domain(domain) if domain is not None else None
        if (
            self._step is not None
            and self._domain is not None
            and not self.permitted_steps(self._domain)
        ):
            raise ValueError(
                f"Step {self._step} does not fit in domain of size {len(self._domain)}."
            )

    @property
    def step(self) -> int | None:
        return self._step

    @property
    def rule_type(self) -> RuleType:
        return RuleType.QUANTITATIVE_PROGRESSION

    def params(self) -> dict[str, Any]:
        return {"step": self._step} if self._step is not None else {}

    def permitted_steps(self, domain: Sequence[AttributeValue]) -> tuple[int, ...]:
        clean = _check_domain(domain)
        candidates = (self._step,) if self._step is not None else ALLOWED_PROGRESSION_STEPS
        return tuple(s for s in candidates if len(clean) >= 1 + (ROW_LENGTH - 1) * abs(s))

    def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool:
        spec = get_attribute_spec(attribute)
        return spec.kind is AttributeKind.ORDINAL and len(self.permitted_steps(spec.domain)) > 0

    def _rows_for_step(
        self,
        clean_domain: tuple[AttributeValue, ...],
        step: int,
    ) -> list[RowTriple]:
        out: list[RowTriple] = []
        for start in range(len(clean_domain)):
            end = start + (ROW_LENGTH - 1) * step
            if 0 <= end < len(clean_domain):
                out.append((clean_domain[start], clean_domain[start + step], clean_domain[end]))
        return out

    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        clean = _check_domain(domain)
        steps = self.permitted_steps(clean)
        if not steps:
            raise ValueError(f"No valid progression step fits domain of length {len(clean)}.")
        step = rng.choice(steps)
        return rng.choice(self._rows_for_step(clean, step))

    def _infer_step(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> int | None:
        if len(row_values) not in (PARTIAL_ROW_LENGTH, ROW_LENGTH) or not _no_bools(row_values):
            return None

        eff_domain = _check_domain(domain) if domain is not None else self._domain
        if eff_domain is not None:
            indices: list[int] = []
            for val in row_values:
                idx = _index_in_domain(val, eff_domain)
                if idx is None:
                    return None
                indices.append(idx)
            step = indices[1] - indices[0]
            if len(indices) == ROW_LENGTH and (indices[2] - indices[1]) != step:
                return None
            if len(indices) == PARTIAL_ROW_LENGTH and not (
                0 <= indices[1] + step < len(eff_domain)
            ):
                return None
        elif all(in_domain(v, ORIENTATIONS) for v in row_values) and any(
            type(v) is int and v >= ORIENTATIONS[1] for v in row_values
        ):
            idx_list = [ORIENTATIONS.index(v) for v in row_values if isinstance(v, int)]
            step = idx_list[1] - idx_list[0]
            if len(idx_list) == ROW_LENGTH and (idx_list[2] - idx_list[1]) != step:
                return None
            if len(idx_list) == PARTIAL_ROW_LENGTH and not (
                0 <= idx_list[1] + step < len(ORIENTATIONS)
            ):
                return None
        elif all(type(v) is int for v in row_values):
            ints = [int(v) for v in row_values if type(v) is int]
            step = ints[1] - ints[0]
            if len(ints) == ROW_LENGTH and (ints[2] - ints[1]) != step:
                return None
        else:
            return None

        if step not in ALLOWED_PROGRESSION_STEPS:
            return None
        if self._step is not None and step != self._step:
            return None
        return step

    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        return len(row_values) == ROW_LENGTH and self._infer_step(row_values, domain) is not None

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        clean = _check_domain(domain)
        steps = self.permitted_steps(clean)
        if not steps:
            raise ValueError(f"No valid progression step fits domain of length {len(clean)}.")
        chosen_step = rng.choice(steps)
        candidates = self._rows_for_step(clean, chosen_step)
        if len(candidates) >= GRID_ROWS:
            picked = rng.sample(candidates, GRID_ROWS)
            return (picked[0], picked[1], picked[2])
        if len(candidates) == 2:
            dup = rng.randrange(2)
            rows_list = [candidates[dup], candidates[dup], candidates[1 - dup]]
            rng.shuffle(rows_list)
            return (rows_list[0], rows_list[1], rows_list[2])
        return (candidates[0], candidates[0], candidates[0])

    def consistent_matrix(
        self,
        rows: Sequence[Sequence[AttributeValue]],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(rows) != GRID_ROWS:
            return False
        if len(rows[0]) != ROW_LENGTH or len(rows[1]) != ROW_LENGTH:
            return False
        if len(rows[2]) not in (PARTIAL_ROW_LENGTH, ROW_LENGTH):
            return False
        s0 = self._infer_step(rows[0], domain)
        s1 = self._infer_step(rows[1], domain)
        s2 = self._infer_step(rows[2], domain)
        return s0 is not None and s0 == s1 == s2


class DistributionOfThree(Rule):
    """Same 3 values in every row under distinct cyclic shifts (3x3 Latin square)."""

    def __init__(self, subset: Sequence[AttributeValue] | None = None) -> None:
        if subset is not None:
            clean = _check_domain(subset)
            if len(clean) != DISTRIBUTION_SUBSET_SIZE:
                raise ValueError(f"Subset must have {DISTRIBUTION_SUBSET_SIZE} values.")
            self._subset: tuple[AttributeValue, ...] | None = clean
        else:
            self._subset = None

    @property
    def subset(self) -> tuple[AttributeValue, ...] | None:
        return self._subset

    @property
    def rule_type(self) -> RuleType:
        return RuleType.DISTRIBUTION_OF_THREE

    def params(self) -> dict[str, Any]:
        if self._subset is None:
            return {}
        return {"subset": [sorted(v) if isinstance(v, frozenset) else v for v in self._subset]}

    def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool:
        spec = get_attribute_spec(attribute)
        if len(spec.domain) < DISTRIBUTION_SUBSET_SIZE:
            return False
        if self._subset is not None:
            return all(in_domain(v, spec.domain) for v in self._subset)
        return True

    @staticmethod
    def _shifts(base: Sequence[AttributeValue]) -> tuple[RowTriple, RowTriple, RowTriple]:
        a, b, c = base[0], base[1], base[2]
        return ((a, b, c), (b, c, a), (c, a, b))

    def _pick_base(
        self,
        rng: random.Random,
        clean_domain: tuple[AttributeValue, ...],
    ) -> RowTriple:
        if len(clean_domain) < DISTRIBUTION_SUBSET_SIZE:
            raise ValueError("Domain needs at least 3 values for DistributionOfThree.")
        if self._subset is not None:
            if not all(in_domain(v, clean_domain) for v in self._subset):
                raise ValueError(f"Subset {self._subset!r} not in domain {clean_domain!r}.")
            return (self._subset[0], self._subset[1], self._subset[2])
        picked = rng.sample(list(clean_domain), DISTRIBUTION_SUBSET_SIZE)
        return (picked[0], picked[1], picked[2])

    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        clean = _check_domain(domain)
        return rng.choice(self._shifts(self._pick_base(rng, clean)))

    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(row_values) != ROW_LENGTH or not _no_bools(row_values):
            return False
        if domain is not None:
            clean = _check_domain(domain)
            if not all(in_domain(v, clean) for v in row_values):
                return False
        typed = tuple((type(v), v) for v in row_values)
        if len(set(typed)) != DISTRIBUTION_SUBSET_SIZE:
            return False
        if self._subset is not None:
            allowed = {tuple((type(v), v) for v in s) for s in self._shifts(self._subset)}
            return typed in allowed
        return True

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        clean = _check_domain(domain)
        rows = list(self._shifts(self._pick_base(rng, clean)))
        rng.shuffle(rows)
        return (rows[0], rows[1], rows[2])

    def consistent_matrix(
        self,
        rows: Sequence[Sequence[AttributeValue]],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(rows) != GRID_ROWS:
            return False
        clean = _check_domain(domain) if domain is not None else None
        if not self.consistent(rows[0], clean) or not self.consistent(rows[1], clean):
            return False

        shifts = [tuple((type(v), v) for v in s) for s in self._shifts(rows[0])]
        r0, r1 = shifts[0], tuple((type(v), v) for v in rows[1])
        if r1 == r0 or r1 not in shifts:
            return False

        expected = next(s for s in shifts if s != r0 and s != r1)
        last = rows[2]
        if len(last) == ROW_LENGTH:
            return self.consistent(last, clean) and tuple((type(v), v) for v in last) == expected
        if len(last) == PARTIAL_ROW_LENGTH:
            if not _no_bools(last):
                return False
            if clean is not None and not all(in_domain(v, clean) for v in last):
                return False
            return tuple((type(v), v) for v in last) == expected[:PARTIAL_ROW_LENGTH]
        return False


class BinaryCellRule(Rule, ABC):
    """Base for `cell3 = combine(cell1, cell2)` rules (arithmetic now; XOR/AND later)."""

    @abstractmethod
    def combine(
        self,
        first: AttributeValue,
        second: AttributeValue,
    ) -> AttributeValue | None: ...

    def valid_triples(self, domain: Sequence[AttributeValue]) -> list[RowTriple]:
        clean = _check_domain(domain)
        triples: list[RowTriple] = []
        for a in clean:
            for b in clean:
                c = self.combine(a, b)
                if c is not None and in_domain(c, clean):
                    triples.append((a, b, c))
        return triples

    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        triples = self.valid_triples(domain)
        if not triples:
            raise ValueError(f"No valid triples in domain {domain!r}.")
        return rng.choice(triples)

    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(row_values) != ROW_LENGTH or not _no_bools(row_values):
            return False
        if domain is not None:
            clean = _check_domain(domain)
            if not all(in_domain(v, clean) for v in row_values):
                return False
        out = self.combine(row_values[0], row_values[1])
        return out is not None and type(out) is type(row_values[2]) and out == row_values[2]

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        triples = self.valid_triples(domain)
        if not triples:
            raise ValueError(f"No valid triples in domain {domain!r}.")
        if len(triples) >= GRID_ROWS:
            # Sample without replacement so rows don't all pick (1, 2, 3) or (3, 2, 1)
            # and collide with QuantitativeProgression.
            picked = rng.sample(triples, GRID_ROWS)
            return (picked[0], picked[1], picked[2])
        picked = [rng.choice(triples) for _ in range(GRID_ROWS)]
        return (picked[0], picked[1], picked[2])

    def consistent_matrix(
        self,
        rows: Sequence[Sequence[AttributeValue]],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(rows) != GRID_ROWS:
            return False
        clean = _check_domain(domain) if domain is not None else None
        if not self.consistent(rows[0], clean) or not self.consistent(rows[1], clean):
            return False
        last = rows[2]
        if len(last) == ROW_LENGTH:
            return self.consistent(last, clean)
        if len(last) == PARTIAL_ROW_LENGTH:
            if not _no_bools(last):
                return False
            if clean is not None and not all(in_domain(v, clean) for v in last):
                return False
            pred = self.combine(last[0], last[1])
            return pred is not None and (clean is None or in_domain(pred, clean))
        return False


class ArithmeticRule(BinaryCellRule):
    """Row addition or subtraction (`cell3 = cell1 +/- cell2`) for `size` and `count`."""

    def __init__(self, operator: str | None = None) -> None:
        if operator is not None and operator not in ARITHMETIC_OPERATORS:
            raise ValueError(f"Invalid operator {operator!r}; expected '+' or '-'.")
        self._operator = operator

    @property
    def operator(self) -> str | None:
        return self._operator

    @property
    def rule_type(self) -> RuleType:
        return RuleType.ARITHMETIC

    def params(self) -> dict[str, Any]:
        return {"operator": self._operator} if self._operator is not None else {}

    def combine(
        self,
        first: AttributeValue,
        second: AttributeValue,
    ) -> AttributeValue | None:
        if self._operator is None:
            raise RuntimeError("combine() requires a fixed operator ('+' or '-').")
        if type(first) is not int or type(second) is not int:
            return None
        return first + second if self._operator == "+" else first - second

    def _candidates(self) -> tuple[ArithmeticRule, ...]:
        if self._operator is not None:
            return (self,)
        return tuple(ArithmeticRule(op) for op in ARITHMETIC_OPERATORS)

    def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool:
        spec = get_attribute_spec(attribute)
        if spec.kind is not AttributeKind.ORDINAL or not spec.supports_arithmetic:
            return False
        return any(len(c.valid_triples(spec.domain)) > 0 for c in self._candidates())

    def valid_triples(self, domain: Sequence[AttributeValue]) -> list[RowTriple]:
        if self._operator is not None:
            return super().valid_triples(domain)
        merged: list[RowTriple] = []
        for cand in self._candidates():
            for triple in cand.valid_triples(domain):
                if triple not in merged:
                    merged.append(triple)
        return merged

    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        if self._operator is not None:
            return super().generate_row_values(rng, domain)
        viable = [c for c in self._candidates() if c.valid_triples(domain)]
        if not viable:
            raise ValueError(f"No valid arithmetic triples in domain {domain!r}.")
        return rng.choice(viable).generate_row_values(rng, domain)

    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if self._operator is not None:
            return super().consistent(row_values, domain)
        return any(c.consistent(row_values, domain) for c in self._candidates())

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        if self._operator is not None:
            return super().generate_matrix_values(rng, domain)
        viable = [c for c in self._candidates() if c.valid_triples(domain)]
        if not viable:
            raise ValueError(f"No valid arithmetic triples in domain {domain!r}.")
        return rng.choice(viable).generate_matrix_values(rng, domain)

    def consistent_matrix(
        self,
        rows: Sequence[Sequence[AttributeValue]],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if self._operator is not None:
            return super().consistent_matrix(rows, domain)
        return any(c.consistent_matrix(rows, domain) for c in self._candidates())
