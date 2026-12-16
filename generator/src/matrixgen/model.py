"""Domain dataclasses: Element, Cell, Matrix, Option, and Item."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from matrixgen.config import (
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
    in_domain,
)


@dataclass(frozen=True)
class Element:
    """Visual attributes of the figure drawn inside a cell."""

    shape: str
    size: int
    shade: int
    count: int
    orientation: int = DEFAULT_ORIENTATION

    def __post_init__(self) -> None:
        checks: tuple[tuple[str, AttributeValue], ...] = (
            ("shape", self.shape),
            ("size", self.size),
            ("shade", self.shade),
            ("count", self.count),
            ("orientation", self.orientation),
        )
        for name, val in checks:
            domain = ATTRIBUTE_SPECS[name].domain
            if not in_domain(val, domain):
                raise ValueError(f"Invalid {name}={val!r}; expected one of {domain!r}.")

        if self.shape in NON_ORIENTABLE_SHAPES and self.orientation != DEFAULT_ORIENTATION:
            raise ValueError(
                f"Shape {self.shape!r} cannot have non-zero orientation ({self.orientation})."
            )

    def get_attribute(self, attribute: str | AttributeName) -> AttributeValue:
        key = attribute.value if isinstance(attribute, AttributeName) else attribute
        if key == "shape":
            return self.shape
        if key == "size":
            return self.size
        if key == "shade":
            return self.shade
        if key == "count":
            return self.count
        if key == "orientation":
            return self.orientation
        raise KeyError(f"Unknown attribute {key!r}.")

    def with_attribute(self, attribute: str | AttributeName, value: AttributeValue) -> Element:
        key = attribute.value if isinstance(attribute, AttributeName) else attribute
        if key == "shape":
            if not isinstance(value, str):
                raise TypeError(f"shape must be str, got {type(value).__name__}")
            # Reset orientation when switching to a circle so we don't fail validation.
            next_orient = (
                DEFAULT_ORIENTATION if value in NON_ORIENTABLE_SHAPES else self.orientation
            )
            return replace(self, shape=value, orientation=next_orient)
        if type(value) is not int:
            raise TypeError(f"{key} must be int, got {type(value).__name__}")
        if key == "size":
            return replace(self, size=value)
        if key == "shade":
            return replace(self, shade=value)
        if key == "count":
            return replace(self, count=value)
        if key == "orientation":
            return replace(self, orientation=value)
        raise KeyError(f"Unknown attribute {key!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "size": self.size,
            "shade": self.shade,
            "count": self.count,
            "orientation": self.orientation,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Element:
        for req in ("shape", "size", "shade", "count"):
            if req not in data:
                raise KeyError(f"Missing required field {req!r}.")
        return cls(
            shape=data["shape"],
            size=data["size"],
            shade=data["shade"],
            count=data["count"],
            orientation=data.get("orientation", DEFAULT_ORIENTATION),
        )


@dataclass(frozen=True)
class Cell:
    element: Element

    def get_attribute(self, attribute: str | AttributeName) -> AttributeValue:
        return self.element.get_attribute(attribute)

    def to_dict(self) -> dict[str, Any]:
        return self.element.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Cell:
        return cls(element=Element.from_dict(data))


@dataclass(frozen=True)
class Matrix:
    """3x3 grid of cells; `rows[2][2]` is `None` once masked for solving/rendering."""

    rows: tuple[tuple[Cell | None, ...], ...]
    missing_pos: tuple[int, int] = MISSING_CELL_POS

    def __post_init__(self) -> None:
        if len(self.rows) != GRID_ROWS:
            raise ValueError(f"Expected {GRID_ROWS} rows, got {len(self.rows)}.")
        mr, mc = self.missing_pos
        if not (0 <= mr < GRID_ROWS and 0 <= mc < GRID_COLS):
            raise ValueError(f"missing_pos {self.missing_pos!r} out of bounds.")
        for r_idx, row in enumerate(self.rows):
            if len(row) != GRID_COLS:
                raise ValueError(f"Row {r_idx} has length {len(row)}, expected {GRID_COLS}.")
            for c_idx, cell in enumerate(row):
                if cell is None and (r_idx, c_idx) != self.missing_pos:
                    raise ValueError(f"Unexpected None at {(r_idx, c_idx)}.")

    @property
    def is_complete(self) -> bool:
        mr, mc = self.missing_pos
        return self.rows[mr][mc] is not None

    def cell_at(self, row: int, col: int) -> Cell | None:
        if not (0 <= row < GRID_ROWS and 0 <= col < GRID_COLS):
            raise IndexError(f"Coordinates {(row, col)} out of bounds.")
        return self.rows[row][col]

    def require_cell(self, row: int, col: int) -> Cell:
        cell = self.cell_at(row, col)
        if cell is None:
            raise ValueError(f"Cell {(row, col)} is masked.")
        return cell

    def mask_missing(self) -> tuple[Matrix, Cell]:
        mr, mc = self.missing_pos
        answer = self.rows[mr][mc]
        if answer is None:
            raise ValueError(f"Cell {self.missing_pos} is already masked.")
        masked_rows = tuple(
            tuple(
                None if (r_idx, c_idx) == self.missing_pos else cell
                for c_idx, cell in enumerate(row)
            )
            for r_idx, row in enumerate(self.rows)
        )
        return Matrix(rows=masked_rows, missing_pos=self.missing_pos), answer

    def visible_attribute_rows(
        self, attribute: str | AttributeName
    ) -> tuple[tuple[AttributeValue, ...], ...]:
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
        return cls(rows=tuple(tuple(r) for r in cells), missing_pos=missing_pos)


@dataclass(frozen=True)
class Option:
    index: int
    cell: Cell
    is_correct: bool
    distractor_type: str | None = None
    misconception: str | None = None

    def __post_init__(self) -> None:
        if not (0 <= self.index < NUM_OPTIONS):
            raise ValueError(f"Option index {self.index} out of range 0..{NUM_OPTIONS - 1}.")
        if self.is_correct and self.distractor_type is not None:
            raise ValueError("Correct option cannot have a distractor_type.")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "index": self.index,
            "attributes": self.cell.to_dict(),
            "is_correct": self.is_correct,
            "distractor_type": self.distractor_type,
        }
        if self.misconception is not None:
            out["misconception"] = self.misconception
        return out


@dataclass(frozen=True)
class AppliedRuleInfo:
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
    passed: bool
    n_matching_options: int
    matching_indices: tuple[int, ...] = ()
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "passed": self.passed,
            "n_matching_options": self.n_matching_options,
        }
        if self.rejection_reason is not None:
            out["rejection_reason"] = self.rejection_reason
        return out


@dataclass(frozen=True)
class Item:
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
            raise ValueError("Item.id cannot be empty.")
        if self.matrix.is_complete:
            raise ValueError("Item.matrix must have its target cell masked.")
        if len(self.options) != NUM_OPTIONS:
            raise ValueError(f"Expected {NUM_OPTIONS} options, got {len(self.options)}.")
        if not (0 <= self.correct_index < NUM_OPTIONS):
            raise ValueError(f"correct_index {self.correct_index} out of range.")
        for idx, opt in enumerate(self.options):
            if opt.index != idx:
                raise ValueError(f"Option indices must be 0..{NUM_OPTIONS - 1}.")
        marked = [idx for idx, opt in enumerate(self.options) if opt.is_correct]
        if marked != [self.correct_index]:
            raise ValueError(
                f"Expected single correct option at {self.correct_index}, got {marked}."
            )
        if self.options[self.correct_index].cell != self.solution:
            raise ValueError("Option at correct_index does not match solution.")
        if len({opt.cell for opt in self.options}) != NUM_OPTIONS:
            raise ValueError("All 8 options must be distinct.")
