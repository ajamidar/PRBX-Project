"""Row-wise matrix rules following Carpenter, Just & Shell (1990).

v1 includes four rules:
- ConstantInRow: same value across a row, changing between rows.
- QuantitativeProgression: steady ordinal step (+1/-1, and +/-2 on domains of size >= 5).
- DistributionOfThree: the same 3 values in each row, shifted cyclically (3x3 Latin square).
- ArithmeticRule: cell3 = cell1 + cell2 or cell1 - cell2 on size and count.

ArithmeticRule inherits from BinaryCellRule (`cell3 = combine(cell1, cell2)`), so
future pattern/overlay rules like XOR or AND can plug in by implementing `combine()`.
"""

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
    is_exact_domain_member,
)

RowTriple = tuple[AttributeValue, AttributeValue, AttributeValue]
MatrixValues = tuple[RowTriple, RowTriple, RowTriple]


def _validate_domain_sequence(domain: Sequence[AttributeValue]) -> tuple[AttributeValue, ...]:
    if not domain:
        raise ValueError("Attribute domain must not be empty.")
    if any(isinstance(v, bool) for v in domain):
        raise ValueError("Attribute domain must not contain boolean values.")
    unique_typed = {(type(v), v) for v in domain}
    if len(unique_typed) != len(domain):
        raise ValueError(f"Attribute domain contains duplicate values: {domain!r}")
    return tuple(domain)


def _exact_index(value: AttributeValue, domain: Sequence[AttributeValue]) -> int | None:
    """Find `value` in `domain`, matching exact type so bools don't match ints."""
    for idx, candidate in enumerate(domain):
        if type(value) is type(candidate) and value == candidate:
            return idx
    return None


def _all_non_bool_values(values: Sequence[AttributeValue]) -> bool:
    return not any(isinstance(v, bool) for v in values)


class Rule(ABC):
    """Base interface for a row-wise rule acting on one attribute."""

    @property
    @abstractmethod
    def rule_type(self) -> RuleType:
        """Enum tag used for difficulty lookup and JSON export."""

    @property
    def weight(self) -> float:
        """Difficulty contribution pulled from config.RULE_WEIGHTS."""
        return RULE_WEIGHTS[self.rule_type]

    def params(self) -> dict[str, Any]:
        """Extra rule parameters (e.g. step or operator) for item JSON metadata."""
        return {}

    @abstractmethod
    def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool:
        """Check whether this rule makes sense for the given attribute."""

    @abstractmethod
    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        """Pick 3 values for a single row using `rng`."""

    @abstractmethod
    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        """Check whether a 3-cell row follows this rule."""

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        """Generate values for all 3 rows of a matrix.

        Subclasses override this when rows have to coordinate with each other
        (e.g. distinct row constants, shared step direction, or Latin-square shifts).
        """
        r0 = self.generate_row_values(rng, domain)
        r1 = self.generate_row_values(rng, domain)
        r2 = self.generate_row_values(rng, domain)
        return (r0, r1, r2)

    @abstractmethod
    def consistent_matrix(
        self,
        rows: Sequence[Sequence[AttributeValue]],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        """Check all 3 rows together (allowing row 2 to have just 2 visible cells)."""


class ConstantInRow(Rule):
    """Each row holds a single value across all 3 columns, but rows differ from one another."""

    @property
    def rule_type(self) -> RuleType:
        return RuleType.CONSTANT_IN_ROW

    def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool:
        spec = get_attribute_spec(attribute)
        return len(spec.domain) >= MIN_DISTINCT_ROWS_FOR_CONSTANT

    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        clean_domain = _validate_domain_sequence(domain)
        chosen = rng.choice(clean_domain)
        return (chosen, chosen, chosen)

    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(row_values) != ROW_LENGTH or not _all_non_bool_values(row_values):
            return False
        if domain is not None:
            clean_domain = _validate_domain_sequence(domain)
            if not all(is_exact_domain_member(v, clean_domain) for v in row_values):
                return False
        v0, v1, v2 = row_values[0], row_values[1], row_values[2]
        return type(v0) is type(v1) is type(v2) and v0 == v1 == v2

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        clean_domain = _validate_domain_sequence(domain)
        if len(clean_domain) < MIN_DISTINCT_ROWS_FOR_CONSTANT:
            raise ValueError(
                f"ConstantInRow requires at least {MIN_DISTINCT_ROWS_FOR_CONSTANT} "
                f"domain values to vary across rows, got {len(clean_domain)}."
            )
        if len(clean_domain) >= GRID_ROWS:
            # Give each row its own value so it's obviously an active row rule
            # rather than an untouched background attribute.
            row_consts = rng.sample(list(clean_domain), GRID_ROWS)
        else:
            # Fallback for 2-element custom domains in tests: make sure both values appear.
            v_a, v_b = clean_domain[0], clean_domain[1]
            dup = rng.choice((v_a, v_b))
            other = v_b if (type(dup) is type(v_a) and dup == v_a) else v_a
            row_consts = [dup, dup, other]
            rng.shuffle(row_consts)
        return (
            (row_consts[0], row_consts[0], row_consts[0]),
            (row_consts[1], row_consts[1], row_consts[1]),
            (row_consts[2], row_consts[2], row_consts[2]),
        )

    def consistent_matrix(
        self,
        rows: Sequence[Sequence[AttributeValue]],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(rows) != GRID_ROWS:
            return False
        clean_domain = _validate_domain_sequence(domain) if domain is not None else None
        if not self.consistent(rows[0], clean_domain) or not self.consistent(rows[1], clean_domain):
            return False

        last_row = rows[2]
        if len(last_row) == ROW_LENGTH:
            if not self.consistent(last_row, clean_domain):
                return False
        elif len(last_row) == PARTIAL_ROW_LENGTH:
            if not _all_non_bool_values(last_row):
                return False
            if clean_domain is not None and not all(
                is_exact_domain_member(v, clean_domain) for v in last_row
            ):
                return False
            if not (type(last_row[0]) is type(last_row[1]) and last_row[0] == last_row[1]):
                return False
        else:
            return False

        distinct_rows = {(type(r[0]), r[0]) for r in rows}
        return len(distinct_rows) >= MIN_DISTINCT_ROWS_FOR_CONSTANT


class QuantitativeProgression(Rule):
    """Constant step along an ordinal domain without wrapping around at the ends."""

    def __init__(
        self,
        step: int | None = None,
        domain: Sequence[AttributeValue] | None = None,
    ) -> None:
        if step is not None and (isinstance(step, bool) or step not in ALLOWED_PROGRESSION_STEPS):
            raise ValueError(
                f"Progression step must be one of {ALLOWED_PROGRESSION_STEPS} "
                f"or None, got {step!r}."
            )
        self._step: int | None = step
        self._domain: tuple[AttributeValue, ...] | None = (
            _validate_domain_sequence(domain) if domain is not None else None
        )
        if (
            self._step is not None
            and self._domain is not None
            and not self.permitted_steps(self._domain)
        ):
            raise ValueError(
                f"Domain of length {len(self._domain)} cannot accommodate step={self._step}."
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
        """Return steps that can fit 3 cells inside `domain` without going out of bounds."""
        clean = _validate_domain_sequence(domain)
        candidates = (self._step,) if self._step is not None else ALLOWED_PROGRESSION_STEPS
        return tuple(step for step in candidates if len(clean) >= 1 + (ROW_LENGTH - 1) * abs(step))

    def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool:
        spec = get_attribute_spec(attribute)
        if spec.kind is not AttributeKind.ORDINAL:
            return False
        return len(self.permitted_steps(spec.domain)) > 0

    def _valid_rows_for_step(
        self,
        clean_domain: tuple[AttributeValue, ...],
        step: int,
    ) -> list[RowTriple]:
        rows: list[RowTriple] = []
        for start in range(len(clean_domain)):
            end = start + (ROW_LENGTH - 1) * step
            if 0 <= end < len(clean_domain):
                rows.append(
                    (
                        clean_domain[start],
                        clean_domain[start + step],
                        clean_domain[end],
                    )
                )
        return rows

    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        clean_domain = _validate_domain_sequence(domain)
        steps = self.permitted_steps(clean_domain)
        if not steps:
            raise ValueError(
                f"No permitted progression steps for domain of length {len(clean_domain)} "
                f"(requested step={self._step!r})."
            )
        chosen_step = rng.choice(steps)
        valid_rows = self._valid_rows_for_step(clean_domain, chosen_step)
        return rng.choice(valid_rows)

    def _infer_row_step(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> int | None:
        if len(row_values) not in (PARTIAL_ROW_LENGTH, ROW_LENGTH):
            return None
        if not _all_non_bool_values(row_values):
            return None

        eff_domain: tuple[AttributeValue, ...] | None = None
        if domain is not None:
            eff_domain = _validate_domain_sequence(domain)
        elif self._domain is not None:
            eff_domain = self._domain

        if eff_domain is not None:
            indices: list[int] = []
            for val in row_values:
                idx = _exact_index(val, eff_domain)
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
        else:
            # If the caller didn't pass a domain to `consistent(row_values)`, handle
            # orientation degrees (0, 45, 90, 135) and plain integer sequences sensibly.
            if all(is_exact_domain_member(v, ORIENTATIONS) for v in row_values) and any(
                type(v) is int and v >= ORIENTATIONS[1] for v in row_values
            ):
                valid_idx = [ORIENTATIONS.index(v) for v in row_values if isinstance(v, int)]
                step = valid_idx[1] - valid_idx[0]
                if len(valid_idx) == ROW_LENGTH and (valid_idx[2] - valid_idx[1]) != step:
                    return None
                if len(valid_idx) == PARTIAL_ROW_LENGTH and not (
                    0 <= valid_idx[1] + step < len(ORIENTATIONS)
                ):
                    return None
            elif all(type(v) is int for v in row_values):
                int_vals = [int(v) for v in row_values if type(v) is int]
                step = int_vals[1] - int_vals[0]
                if len(int_vals) == ROW_LENGTH and (int_vals[2] - int_vals[1]) != step:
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
        if len(row_values) != ROW_LENGTH:
            return False
        return self._infer_row_step(row_values, domain=domain) is not None

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        clean_domain = _validate_domain_sequence(domain)
        steps = self.permitted_steps(clean_domain)
        if not steps:
            raise ValueError(
                f"No permitted progression steps for domain of length {len(clean_domain)} "
                f"(requested step={self._step!r})."
            )
        # Keep the same step across all 3 rows so the direction doesn't flip mid-matrix.
        chosen_step = rng.choice(steps)
        valid_rows = self._valid_rows_for_step(clean_domain, chosen_step)
        if len(valid_rows) >= GRID_ROWS:
            picked = rng.sample(valid_rows, GRID_ROWS)
            return (picked[0], picked[1], picked[2])
        if len(valid_rows) == 2:
            dup_idx = rng.randrange(2)
            other_idx = 1 - dup_idx
            rows_list = [valid_rows[dup_idx], valid_rows[dup_idx], valid_rows[other_idx]]
            rng.shuffle(rows_list)
            return (rows_list[0], rows_list[1], rows_list[2])
        return (valid_rows[0], valid_rows[0], valid_rows[0])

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

        s0 = self._infer_row_step(rows[0], domain=domain)
        s1 = self._infer_row_step(rows[1], domain=domain)
        s2 = self._infer_row_step(rows[2], domain=domain)
        if s0 is None or s1 is None or s2 is None:
            return False
        return s0 == s1 == s2


class DistributionOfThree(Rule):
    """Each row shows the same 3 values in a different cyclic shift.

    For a 3x3 grid, permuting the 3 cyclic shifts `(a, b, c)`, `(b, c, a)`, and
    `(c, a, b)` produces every possible 3x3 Latin square on those 3 values, so
    every column automatically contains all 3 values too.
    """

    def __init__(self, subset: Sequence[AttributeValue] | None = None) -> None:
        if subset is not None:
            clean_subset = _validate_domain_sequence(subset)
            if len(clean_subset) != DISTRIBUTION_SUBSET_SIZE:
                raise ValueError(
                    f"DistributionOfThree subset must contain exactly "
                    f"{DISTRIBUTION_SUBSET_SIZE} distinct values, got {len(clean_subset)}."
                )
            self._subset: tuple[AttributeValue, ...] | None = clean_subset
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
            return all(is_exact_domain_member(v, spec.domain) for v in self._subset)
        return True

    @staticmethod
    def _cyclic_shifts(base: tuple[AttributeValue, ...]) -> tuple[RowTriple, RowTriple, RowTriple]:
        v0, v1, v2 = base[0], base[1], base[2]
        return (
            (v0, v1, v2),
            (v1, v2, v0),
            (v2, v0, v1),
        )

    def _resolve_base_triple(
        self,
        rng: random.Random,
        clean_domain: tuple[AttributeValue, ...],
    ) -> tuple[AttributeValue, AttributeValue, AttributeValue]:
        if len(clean_domain) < DISTRIBUTION_SUBSET_SIZE:
            raise ValueError(
                f"DistributionOfThree requires at least {DISTRIBUTION_SUBSET_SIZE} "
                f"domain values, got {len(clean_domain)}."
            )
        if self._subset is not None:
            if not all(is_exact_domain_member(v, clean_domain) for v in self._subset):
                raise ValueError(
                    f"Configured subset {self._subset!r} is not contained in "
                    f"domain {clean_domain!r}."
                )
            return (self._subset[0], self._subset[1], self._subset[2])
        sampled = rng.sample(list(clean_domain), DISTRIBUTION_SUBSET_SIZE)
        return (sampled[0], sampled[1], sampled[2])

    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        clean_domain = _validate_domain_sequence(domain)
        base = self._resolve_base_triple(rng, clean_domain)
        shifts = self._cyclic_shifts(base)
        return rng.choice(shifts)

    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(row_values) != ROW_LENGTH or not _all_non_bool_values(row_values):
            return False
        if domain is not None:
            clean_domain = _validate_domain_sequence(domain)
            if not all(is_exact_domain_member(v, clean_domain) for v in row_values):
                return False
        typed_items = tuple((type(v), v) for v in row_values)
        if len(set(typed_items)) != DISTRIBUTION_SUBSET_SIZE:
            return False
        if self._subset is not None:
            shifts = self._cyclic_shifts(self._subset)
            typed_shifts = {tuple((type(v), v) for v in s) for s in shifts}
            return typed_items in typed_shifts
        return True

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        clean_domain = _validate_domain_sequence(domain)
        base = self._resolve_base_triple(rng, clean_domain)
        shifts_list = list(self._cyclic_shifts(base))
        rng.shuffle(shifts_list)
        return (shifts_list[0], shifts_list[1], shifts_list[2])

    def consistent_matrix(
        self,
        rows: Sequence[Sequence[AttributeValue]],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(rows) != GRID_ROWS:
            return False
        clean_domain = _validate_domain_sequence(domain) if domain is not None else None
        if not self.consistent(rows[0], clean_domain) or not self.consistent(rows[1], clean_domain):
            return False

        r0: RowTriple = (rows[0][0], rows[0][1], rows[0][2])
        shifts = self._cyclic_shifts(r0)
        typed_shifts = [tuple((type(v), v) for v in s) for s in shifts]
        typed_r0 = typed_shifts[0]
        typed_r1 = tuple((type(v), v) for v in rows[1])

        if typed_r1 == typed_r0 or typed_r1 not in typed_shifts:
            return False

        remaining_typed = next(s for s in typed_shifts if s != typed_r0 and s != typed_r1)
        last_row = rows[2]
        if len(last_row) == ROW_LENGTH:
            if not self.consistent(last_row, clean_domain):
                return False
            return tuple((type(v), v) for v in last_row) == remaining_typed
        if len(last_row) == PARTIAL_ROW_LENGTH:
            if not _all_non_bool_values(last_row):
                return False
            if clean_domain is not None and not all(
                is_exact_domain_member(v, clean_domain) for v in last_row
            ):
                return False
            return tuple((type(v), v) for v in last_row) == remaining_typed[:PARTIAL_ROW_LENGTH]
        return False


class BinaryCellRule(Rule, ABC):
    """Shared base for rules of the form `cell3 = combine(cell1, cell2)`.

    Used by ArithmeticRule now, and makes it trivial to add XOR / AND / OR pattern
    rules later by just writing `combine()` and `applies_to()`.
    """

    @abstractmethod
    def combine(
        self,
        first: AttributeValue,
        second: AttributeValue,
    ) -> AttributeValue | None:
        """Compute cell 3 from cells 1 and 2, or return None if the types don't apply."""

    def valid_triples(
        self,
        domain: Sequence[AttributeValue],
    ) -> list[RowTriple]:
        """List every `(c1, c2, c3)` triple where all three values stay inside `domain`."""
        clean_domain = _validate_domain_sequence(domain)
        triples: list[RowTriple] = []
        for first in clean_domain:
            for second in clean_domain:
                third = self.combine(first, second)
                if third is not None and is_exact_domain_member(third, clean_domain):
                    triples.append((first, second, third))
        return triples

    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        triples = self.valid_triples(domain)
        if not triples:
            raise ValueError(
                f"{type(self).__name__} has no valid in-domain triples for domain {domain!r}."
            )
        return rng.choice(triples)

    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if len(row_values) != ROW_LENGTH or not _all_non_bool_values(row_values):
            return False
        if domain is not None:
            clean_domain = _validate_domain_sequence(domain)
            if not all(is_exact_domain_member(v, clean_domain) for v in row_values):
                return False
        expected = self.combine(row_values[0], row_values[1])
        return (
            expected is not None
            and type(expected) is type(row_values[2])
            and expected == row_values[2]
        )

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        triples = self.valid_triples(domain)
        if not triples:
            raise ValueError(
                f"{type(self).__name__} has no valid in-domain triples for domain {domain!r}."
            )
        if len(triples) >= GRID_ROWS:
            # Pick 3 distinct triples so we don't repeat e.g. (1, 2, 3) across rows,
            # which could otherwise look like a +1 progression.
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
        clean_domain = _validate_domain_sequence(domain) if domain is not None else None
        if not self.consistent(rows[0], clean_domain) or not self.consistent(rows[1], clean_domain):
            return False

        last_row = rows[2]
        if len(last_row) == ROW_LENGTH:
            return self.consistent(last_row, clean_domain)
        if len(last_row) == PARTIAL_ROW_LENGTH:
            if not _all_non_bool_values(last_row):
                return False
            if clean_domain is not None and not all(
                is_exact_domain_member(v, clean_domain) for v in last_row
            ):
                return False
            predicted = self.combine(last_row[0], last_row[1])
            if predicted is None:
                return False
            return clean_domain is None or is_exact_domain_member(predicted, clean_domain)
        return False


class ArithmeticRule(BinaryCellRule):
    """Row arithmetic (`cell3 = cell1 + cell2` or `cell1 - cell2`) on `count` and `size`.

    If `operator` is left as `None`, generation picks `+` or `-` via `rng` (and keeps
    that same operator for all 3 rows), while consistency checks accept either `+` or `-`
    as long as all 3 rows agree on which one is being used.
    """

    def __init__(self, operator: str | None = None) -> None:
        if operator is not None and operator not in ARITHMETIC_OPERATORS:
            raise ValueError(
                f"ArithmeticRule operator must be one of {ARITHMETIC_OPERATORS} or None, "
                f"got {operator!r}."
            )
        self._operator: str | None = operator

    @property
    def operator(self) -> str | None:
        return self._operator

    @property
    def rule_type(self) -> RuleType:
        return RuleType.ARITHMETIC

    def params(self) -> dict[str, Any]:
        return {"operator": self._operator} if self._operator is not None else {}

    @staticmethod
    def _apply_op(op: str, first: AttributeValue, second: AttributeValue) -> int | None:
        if type(first) is not int or type(second) is not int:
            return None
        return first + second if op == "+" else first - second

    def combine(
        self,
        first: AttributeValue,
        second: AttributeValue,
    ) -> AttributeValue | None:
        if self._operator is None:
            raise RuntimeError(
                "combine() requires a concrete operator; use ArithmeticRule('+') or ('-')."
            )
        return self._apply_op(self._operator, first, second)

    def _bound_candidates(self) -> tuple[ArithmeticRule, ...]:
        if self._operator is not None:
            return (self,)
        return tuple(ArithmeticRule(operator=op) for op in ARITHMETIC_OPERATORS)

    def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool:
        spec = get_attribute_spec(attribute)
        if spec.kind is not AttributeKind.ORDINAL or not spec.supports_arithmetic:
            return False
        return any(
            len(candidate.valid_triples(spec.domain)) > 0 for candidate in self._bound_candidates()
        )

    def valid_triples(
        self,
        domain: Sequence[AttributeValue],
    ) -> list[RowTriple]:
        if self._operator is not None:
            return super().valid_triples(domain)
        combined: list[RowTriple] = []
        for candidate in self._bound_candidates():
            for triple in candidate.valid_triples(domain):
                if triple not in combined:
                    combined.append(triple)
        return combined

    def generate_row_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> RowTriple:
        if self._operator is not None:
            return super().generate_row_values(rng, domain)
        viable = [c for c in self._bound_candidates() if c.valid_triples(domain)]
        if not viable:
            raise ValueError(f"ArithmeticRule has no valid in-domain triples for {domain!r}.")
        chosen_rule = rng.choice(viable)
        return chosen_rule.generate_row_values(rng, domain)

    def consistent(
        self,
        row_values: Sequence[AttributeValue],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if self._operator is not None:
            return super().consistent(row_values, domain=domain)
        return any(
            candidate.consistent(row_values, domain=domain)
            for candidate in self._bound_candidates()
        )

    def generate_matrix_values(
        self,
        rng: random.Random,
        domain: Sequence[AttributeValue],
    ) -> MatrixValues:
        if self._operator is not None:
            return super().generate_matrix_values(rng, domain)
        viable = [c for c in self._bound_candidates() if c.valid_triples(domain)]
        if not viable:
            raise ValueError(f"ArithmeticRule has no valid in-domain triples for {domain!r}.")
        chosen_rule = rng.choice(viable)
        return chosen_rule.generate_matrix_values(rng, domain)

    def consistent_matrix(
        self,
        rows: Sequence[Sequence[AttributeValue]],
        domain: Sequence[AttributeValue] | None = None,
    ) -> bool:
        if self._operator is not None:
            return super().consistent_matrix(rows, domain=domain)
        return any(
            candidate.consistent_matrix(rows, domain=domain)
            for candidate in self._bound_candidates()
        )
