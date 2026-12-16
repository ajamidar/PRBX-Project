"""Data models for figures, cells, 3x3 matrices, answer options, and items.

Everything here is frozen so instances can be safely hashed and put into sets
(useful for checking option uniqueness and deduplicating generated items).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from matrixgen.config import (
    ATTRIBUTE_ORDER,
    ATTRIBUTE_SPECS,
    DEFAULT_ORIENTATION,
    GENERATOR_VERSION,
    GRID_COLS,
    GRID_ROWS,
    MISSING_CELL_POS,
    NON_ORIENTABLE_SHAPES,
    NUM_OPTIONS,
    AttributeName,
    AttributeValue,
    DifficultyLevel,
    RuleType,
    is_exact_domain_member,
)

_CORE_ATTRIBUTE_NAMES: frozenset[str] = frozenset(attr.value for attr in ATTRIBUTE_ORDER)


def _serialize_attr_value(value: AttributeValue) -> str | int | list[str]:
    if isinstance(value, frozenset):
        return sorted(value)
    return value


def _deserialize_attr_value(raw: Any) -> AttributeValue:
    if isinstance(raw, bool):
        raise ValueError("Boolean attribute values are not supported.")
    if isinstance(raw, (str, int)):
        return raw
    if isinstance(raw, (list, tuple, set, frozenset)) and all(isinstance(x, str) for x in raw):
        return frozenset(raw)
    raise ValueError(f"Unsupported attribute value representation: {raw!r}")


@dataclass(frozen=True)
class Element:
    """A figure drawn inside a cell.

    Core v1 attributes are typed fields; `extras` holds sorted `(name, value)`
    pairs so new attributes (like pattern fills or line overlays) can be added
    in config without rewriting the model layer.
    """

    shape: str
    size: int
    shade: int
    count: int
    orientation: int = DEFAULT_ORIENTATION
    extras: tuple[tuple[str, AttributeValue], ...] = ()

    def __post_init__(self) -> None:
        core_values: tuple[tuple[str, AttributeValue], ...] = (
            (AttributeName.SHAPE.value, self.shape),
            (AttributeName.SIZE.value, self.size),
            (AttributeName.SHADE.value, self.shade),
            (AttributeName.COUNT.value, self.count),
            (AttributeName.ORIENTATION.value, self.orientation),
        )
        for attr_name, val in core_values:
            spec = ATTRIBUTE_SPECS[attr_name]
            if not is_exact_domain_member(val, spec.domain):
                raise ValueError(
                    f"Invalid value {val!r} for attribute {attr_name!r}; "
                    f"expected one of {spec.domain!r}."
                )

        if self.shape in NON_ORIENTABLE_SHAPES and self.orientation != DEFAULT_ORIENTATION:
            raise ValueError(
                f"Shape {self.shape!r} is rotationally invariant and must use "
                f"orientation={DEFAULT_ORIENTATION}, got {self.orientation}."
            )

        if self.extras:
            seen_keys: set[str] = set()
            for key, val in self.extras:
                if key in _CORE_ATTRIBUTE_NAMES:
                    raise ValueError(
                        f"Core attribute {key!r} must not be passed in Element.extras."
                    )
                if key in seen_keys:
                    raise ValueError(f"Duplicate extra attribute {key!r} in Element.extras.")
                seen_keys.add(key)
                if isinstance(val, bool):
                    raise ValueError(f"Extra attribute {key!r} must not use bool value.")
                if key in ATTRIBUTE_SPECS and not is_exact_domain_member(
                    val, ATTRIBUTE_SPECS[key].domain
                ):
                    raise ValueError(
                        f"Invalid value {val!r} for registered extra attribute {key!r}."
                    )
            # Keep extras sorted by key so two elements with the same extra
            # attributes always compare and hash equal.
            sorted_extras = tuple(sorted(self.extras, key=lambda pair: pair[0]))
            if sorted_extras != self.extras:
                object.__setattr__(self, "extras", sorted_extras)

    def get_attribute(self, attribute: str | AttributeName) -> AttributeValue:
        key = attribute.value if isinstance(attribute, AttributeName) else attribute
        if key == AttributeName.SHAPE.value:
            return self.shape
        if key == AttributeName.SIZE.value:
            return self.size
        if key == AttributeName.SHADE.value:
            return self.shade
        if key == AttributeName.COUNT.value:
            return self.count
        if key == AttributeName.ORIENTATION.value:
            return self.orientation
        for extra_key, extra_val in self.extras:
            if extra_key == key:
                return extra_val
        raise KeyError(f"Attribute {key!r} is not present on Element.")

    def with_attribute(self, attribute: str | AttributeName, value: AttributeValue) -> Element:
        """Return a copy with one attribute changed.

        Switching `shape` to a circle resets `orientation` to 0 so distractor
        perturbation never creates a rotated circle that looks identical to an
        unrotated one.
        """
        mapping = self.attribute_map()
        key = attribute.value if isinstance(attribute, AttributeName) else attribute
        mapping[key] = value
        if (
            key == AttributeName.SHAPE.value
            and isinstance(value, str)
            and value in NON_ORIENTABLE_SHAPES
        ):
            mapping[AttributeName.ORIENTATION.value] = DEFAULT_ORIENTATION
        return Element.from_mapping(mapping)

    def attribute_map(self) -> dict[str, AttributeValue]:
        result: dict[str, AttributeValue] = {
            AttributeName.SHAPE.value: self.shape,
            AttributeName.SIZE.value: self.size,
            AttributeName.SHADE.value: self.shade,
            AttributeName.COUNT.value: self.count,
            AttributeName.ORIENTATION.value: self.orientation,
        }
        for extra_key, extra_val in self.extras:
            result[extra_key] = extra_val
        return result

    def to_dict(self) -> dict[str, Any]:
        return {k: _serialize_attr_value(v) for k, v in self.attribute_map().items()}

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, AttributeValue]) -> Element:
        missing = [
            attr.value
            for attr in ATTRIBUTE_ORDER
            if attr is not AttributeName.ORIENTATION and attr.value not in mapping
        ]
        if missing:
            raise KeyError(f"Missing required Element attributes: {missing}")

        shape = mapping[AttributeName.SHAPE.value]
        size = mapping[AttributeName.SIZE.value]
        shade = mapping[AttributeName.SHADE.value]
        count = mapping[AttributeName.COUNT.value]
        orientation = mapping.get(AttributeName.ORIENTATION.value, DEFAULT_ORIENTATION)

        if not isinstance(shape, str):
            raise TypeError(f"shape must be str, got {type(shape).__name__}")
        if type(size) is not int:
            raise TypeError(f"size must be int, got {type(size).__name__}")
        if type(shade) is not int:
            raise TypeError(f"shade must be int, got {type(shade).__name__}")
        if type(count) is not int:
            raise TypeError(f"count must be int, got {type(count).__name__}")
        if type(orientation) is not int:
            raise TypeError(f"orientation must be int, got {type(orientation).__name__}")

        extras = tuple(
            sorted(
                ((k, v) for k, v in mapping.items() if k not in _CORE_ATTRIBUTE_NAMES),
                key=lambda pair: pair[0],
            )
        )
        return cls(
            shape=shape,
            size=size,
            shade=shade,
            count=count,
            orientation=orientation,
            extras=extras,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Element:
        parsed = {k: _deserialize_attr_value(v) for k, v in data.items()}
        return cls.from_mapping(parsed)


@dataclass(frozen=True)
class Cell:
    """A single cell in the matrix or in the answer options list.

    v1 uses one `element` per cell; `overlays` leaves room for multi-layer
    figures later on.
    """

    element: Element
    overlays: tuple[Element, ...] = ()

    def get_attribute(self, attribute: str | AttributeName) -> AttributeValue:
        return self.element.get_attribute(attribute)

    def to_dict(self) -> dict[str, Any]:
        payload = self.element.to_dict()
        if self.overlays:
            payload["overlays"] = [overlay.to_dict() for overlay in self.overlays]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Cell:
        raw_copy = dict(data)
        raw_overlays = raw_copy.pop("overlays", ())
        overlays = tuple(Element.from_dict(item) for item in raw_overlays)
        return cls(element=Element.from_dict(raw_copy), overlays=overlays)


@dataclass(frozen=True)
class Matrix:
    """A 3x3 grid of cells where the bottom-right target cell can be masked out.

    Once masked (`cell_at(2, 2) is None`), the answer isn't stored anywhere on
    the Matrix object, so the solver can't accidentally peek at it.
    """

    rows: tuple[tuple[Cell | None, ...], ...]
    missing_pos: tuple[int, int] = MISSING_CELL_POS

    def __post_init__(self) -> None:
        if len(self.rows) != GRID_ROWS:
            raise ValueError(f"Matrix must have {GRID_ROWS} rows, got {len(self.rows)}.")
        mr, mc = self.missing_pos
        if not (0 <= mr < GRID_ROWS and 0 <= mc < GRID_COLS):
            raise ValueError(
                f"Invalid missing_pos {self.missing_pos!r} for {GRID_ROWS}x{GRID_COLS} grid."
            )
        for r_idx, row in enumerate(self.rows):
            if len(row) != GRID_COLS:
                raise ValueError(
                    f"Matrix row {r_idx} must have {GRID_COLS} columns, got {len(row)}."
                )
            for c_idx, cell in enumerate(row):
                if cell is None and (r_idx, c_idx) != self.missing_pos:
                    raise ValueError(
                        f"Unexpected missing cell at {(r_idx, c_idx)}; "
                        f"only missing_pos={self.missing_pos} may be None."
                    )

    @property
    def is_complete(self) -> bool:
        mr, mc = self.missing_pos
        return self.rows[mr][mc] is not None

    def cell_at(self, row: int, col: int) -> Cell | None:
        if not (0 <= row < GRID_ROWS and 0 <= col < GRID_COLS):
            raise IndexError(f"Cell coordinates {(row, col)} out of bounds.")
        return self.rows[row][col]

    def require_cell(self, row: int, col: int) -> Cell:
        cell = self.cell_at(row, col)
        if cell is None:
            raise ValueError(f"Cell at {(row, col)} is masked (None).")
        return cell

    def mask_missing(self) -> tuple[Matrix, Cell]:
        """Strip out the cell at `missing_pos` and return `(masked_matrix, answer_cell)`."""
        mr, mc = self.missing_pos
        solution = self.rows[mr][mc]
        if solution is None:
            raise ValueError(f"Matrix cell at {self.missing_pos} is already masked.")
        masked_rows = tuple(
            tuple(
                None if (r_idx, c_idx) == self.missing_pos else cell
                for c_idx, cell in enumerate(row)
            )
            for r_idx, row in enumerate(self.rows)
        )
        return Matrix(rows=masked_rows, missing_pos=self.missing_pos), solution

    def visible_attribute_rows(
        self, attribute: str | AttributeName
    ) -> tuple[tuple[AttributeValue, ...], ...]:
        """Collect visible values for one attribute row by row, skipping any masked cell."""
        return tuple(
            tuple(cell.get_attribute(attribute) for cell in row if cell is not None)
            for row in self.rows
        )

    def to_grid_dicts(self) -> list[list[dict[str, Any] | None]]:
        return [[None if cell is None else cell.to_dict() for cell in row] for row in self.rows]

    @classmethod
    def from_cells(
        cls,
        cells: Sequence[Sequence[Cell | None]],
        missing_pos: tuple[int, int] = MISSING_CELL_POS,
    ) -> Matrix:
        return cls(
            rows=tuple(tuple(row) for row in cells),
            missing_pos=missing_pos,
        )


@dataclass(frozen=True)
class Option:
    """One of the 8 answer choices shown beneath the matrix."""

    index: int
    cell: Cell
    is_correct: bool
    distractor_type: str | None = None
    misconception: str | None = None

    def __post_init__(self) -> None:
        if not (0 <= self.index < NUM_OPTIONS):
            raise ValueError(f"Option.index must be in 0..{NUM_OPTIONS - 1}, got {self.index}.")
        if self.is_correct and self.distractor_type is not None:
            raise ValueError("Correct option must have distractor_type=None.")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "index": self.index,
            "attributes": self.cell.to_dict(),
            "is_correct": self.is_correct,
            "distractor_type": self.distractor_type,
        }
        if self.misconception is not None:
            payload["misconception"] = self.misconception
        return payload


@dataclass(frozen=True)
class AppliedRuleInfo:
    """Metadata record of which rule generated a given attribute."""

    attribute: str
    rule_type: RuleType
    params: Mapping[str, Any] = field(default_factory=dict)
    weight: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attribute": self.attribute,
            "type": self.rule_type.value,
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class DifficultyFeatures:
    """Item features logged for difficulty prediction and later IRT analysis."""

    n_rules: int
    rule_types: tuple[str, ...]
    attributes_varied: tuple[str, ...]
    distractor_similarity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rules": self.n_rules,
            "rule_types": list(self.rule_types),
            "attributes_varied": list(self.attributes_varied),
            "distractor_similarity": self.distractor_similarity,
        }


@dataclass(frozen=True)
class VerificationInfo:
    """Result from running the independent solver over an item."""

    passed: bool
    n_matching_options: int
    matching_indices: tuple[int, ...] = ()
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "passed": self.passed,
            "n_matching_options": self.n_matching_options,
        }
        if self.rejection_reason is not None:
            payload["rejection_reason"] = self.rejection_reason
        return payload


@dataclass(frozen=True)
class Item:
    """A complete 3x3 matrix problem with 8 unique options and item metadata."""

    id: str
    seed: int
    level: DifficultyLevel
    predicted_difficulty: float
    features: DifficultyFeatures
    rules: tuple[AppliedRuleInfo, ...]
    matrix: Matrix
    solution: Cell
    options: tuple[Option, ...]
    correct_index: int
    verification: VerificationInfo | None = None
    generator_version: str = GENERATOR_VERSION

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Item.id must be non-empty.")
        if self.matrix.is_complete:
            raise ValueError("Item.matrix must have its target cell masked (None).")
        if len(self.options) != NUM_OPTIONS:
            raise ValueError(
                f"Item must have exactly {NUM_OPTIONS} options, got {len(self.options)}."
            )
        if not (0 <= self.correct_index < NUM_OPTIONS):
            raise ValueError(
                f"Item.correct_index must be in 0..{NUM_OPTIONS - 1}, got {self.correct_index}."
            )
        for expected_idx, opt in enumerate(self.options):
            if opt.index != expected_idx:
                raise ValueError(
                    f"Option indices must be contiguous 0..{NUM_OPTIONS - 1}; "
                    f"expected {expected_idx}, got {opt.index}."
                )
        correct_flags = [idx for idx, opt in enumerate(self.options) if opt.is_correct]
        if correct_flags != [self.correct_index]:
            raise ValueError(
                f"Exactly one option at correct_index={self.correct_index} must be marked "
                f"is_correct=True, got indices {correct_flags}."
            )
        if self.options[self.correct_index].cell != self.solution:
            raise ValueError("Option at correct_index does not match Item.solution.")
        distinct_cells = {opt.cell for opt in self.options}
        if len(distinct_cells) != NUM_OPTIONS:
            raise ValueError("All 8 answer options in an Item must be distinct.")
