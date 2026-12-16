"""Attribute domains, rule weights, and level definitions.

References:
- Carpenter, Just & Shell (1990): cognitive rule taxonomy and working-memory load.
- Embretson (1998): cognitive design system approach to predicting item difficulty.
- Matzen et al. (2010): software generation of 3x3 matrices and distractors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import TypeAlias

AttributeValue: TypeAlias = str | int | frozenset[str]

GENERATOR_VERSION = "0.1.0"

GRID_ROWS = 3
GRID_COLS = 3
ROW_LENGTH = GRID_COLS
MISSING_CELL_POS: tuple[int, int] = (2, 2)
PARTIAL_ROW_LENGTH = GRID_COLS - 1

NUM_OPTIONS = 8
NUM_DISTRACTORS = NUM_OPTIONS - 1

MIN_RULES_PER_ITEM = 1
MAX_RULES_PER_ITEM = 4
DISTRIBUTION_SUBSET_SIZE = 3
MIN_DISTINCT_ROWS_FOR_CONSTANT = 2


class AttributeKind(str, Enum):
    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    PATTERN = "pattern"


class AttributeName(str, Enum):
    SHAPE = "shape"
    SIZE = "size"
    SHADE = "shade"
    COUNT = "count"
    ORIENTATION = "orientation"


SHAPES: tuple[str, ...] = ("triangle", "square", "pentagon", "hexagon", "circle")

# Circles look identical under rotation, so they stay fixed at 0 deg.
NON_ORIENTABLE_SHAPES: frozenset[str] = frozenset({"circle"})
ORIENTABLE_SHAPES: tuple[str, ...] = tuple(s for s in SHAPES if s not in NON_ORIENTABLE_SHAPES)

# 1-based scales for size and count keep 0 out of arithmetic rules.
SIZES: tuple[int, ...] = (1, 2, 3)
SHADES: tuple[int, ...] = (0, 1, 2, 3)
COUNTS: tuple[int, ...] = (1, 2, 3, 4)
ORIENTATIONS: tuple[int, ...] = (0, 45, 90, 135)
DEFAULT_ORIENTATION = 0

# Greyscale fills only (level 3 stops short of #000000 so black outlines stay clear).
SHADE_GREYSCALE_FILLS: dict[int, str] = {
    0: "#FFFFFF",
    1: "#C2C2C2",
    2: "#7A7A7A",
    3: "#2B2B2B",
}

ALLOWED_PROGRESSION_STEPS: tuple[int, ...] = (-2, -1, 1, 2)
ARITHMETIC_OPERATORS: tuple[str, ...] = ("+", "-")


def in_domain(value: object, domain: Sequence[AttributeValue]) -> bool:
    """Membership check that doesn't let bool match int (True == 1 in Python)."""
    return any(type(value) is type(item) and value == item for item in domain)


@dataclass(frozen=True)
class AttributeSpec:
    name: str
    kind: AttributeKind
    domain: tuple[AttributeValue, ...]
    supports_arithmetic: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("AttributeSpec.name cannot be empty.")
        if len(self.domain) < DISTRIBUTION_SUBSET_SIZE:
            raise ValueError(
                f"Attribute {self.name!r} needs at least {DISTRIBUTION_SUBSET_SIZE} values."
            )
        if any(isinstance(v, bool) for v in self.domain):
            raise ValueError(f"Attribute {self.name!r} domain cannot contain bools.")
        if len({(type(v), v) for v in self.domain}) != len(self.domain):
            raise ValueError(f"Attribute {self.name!r} domain has duplicate entries.")
        if self.supports_arithmetic:
            if self.kind is not AttributeKind.ORDINAL:
                raise ValueError(f"Arithmetic attribute {self.name!r} must be ORDINAL.")
            if not all(type(v) is int for v in self.domain):
                raise ValueError(f"Arithmetic attribute {self.name!r} must have integer values.")


ATTRIBUTE_ORDER: tuple[AttributeName, ...] = (
    AttributeName.SHAPE,
    AttributeName.SIZE,
    AttributeName.SHADE,
    AttributeName.COUNT,
    AttributeName.ORIENTATION,
)

ATTRIBUTE_SPECS: dict[str, AttributeSpec] = {
    AttributeName.SHAPE.value: AttributeSpec(
        name=AttributeName.SHAPE.value,
        kind=AttributeKind.CATEGORICAL,
        domain=SHAPES,
    ),
    AttributeName.SIZE.value: AttributeSpec(
        name=AttributeName.SIZE.value,
        kind=AttributeKind.ORDINAL,
        domain=SIZES,
        supports_arithmetic=True,
    ),
    AttributeName.SHADE.value: AttributeSpec(
        name=AttributeName.SHADE.value,
        kind=AttributeKind.ORDINAL,
        domain=SHADES,
    ),
    AttributeName.COUNT.value: AttributeSpec(
        name=AttributeName.COUNT.value,
        kind=AttributeKind.ORDINAL,
        domain=COUNTS,
        supports_arithmetic=True,
    ),
    AttributeName.ORIENTATION.value: AttributeSpec(
        name=AttributeName.ORIENTATION.value,
        kind=AttributeKind.ORDINAL,
        domain=ORIENTATIONS,
    ),
}


def get_attribute_spec(attribute: str | AttributeName | AttributeSpec) -> AttributeSpec:
    if isinstance(attribute, AttributeSpec):
        return attribute
    key = attribute.value if isinstance(attribute, AttributeName) else attribute
    if key not in ATTRIBUTE_SPECS:
        raise KeyError(f"Unknown attribute {key!r}.")
    return ATTRIBUTE_SPECS[key]


class RuleType(str, Enum):
    CONSTANT_IN_ROW = "constant_in_row"
    QUANTITATIVE_PROGRESSION = "quantitative_progression"
    DISTRIBUTION_OF_THREE = "distribution_of_three"
    ARITHMETIC = "arithmetic"


# Rank order follows Carpenter, Just & Shell (1990). Values are initial guesses
# to be calibrated against empirical pilot data.
RULE_WEIGHTS: dict[RuleType, float] = {
    RuleType.CONSTANT_IN_ROW: 1.0,
    RuleType.QUANTITATIVE_PROGRESSION: 1.8,
    RuleType.DISTRIBUTION_OF_THREE: 2.5,
    RuleType.ARITHMETIC: 3.0,
}


@dataclass(frozen=True)
class DifficultyModelWeights:
    """Linear coefficients for predicted difficulty (initial guesses for calibration)."""

    n_rules_coeff: float = 0.8
    attributes_varied_coeff: float = 0.5
    distractor_similarity_coeff: float = 1.5


DIFFICULTY_MODEL_WEIGHTS = DifficultyModelWeights()


class DifficultyLevel(IntEnum):
    PRACTICE = 0
    EASY = 1
    MEDIUM = 2
    HARD = 3
    VERY_HARD = 4


@dataclass(frozen=True)
class LevelSpec:
    level: DifficultyLevel
    label: str
    n_rules: int
    allowed_rule_types: tuple[RuleType, ...]
    required_any_rule_types: tuple[RuleType, ...]
    single_attr_perturbation_prob: float


LEVEL_SPECS: dict[DifficultyLevel, LevelSpec] = {
    DifficultyLevel.PRACTICE: LevelSpec(
        level=DifficultyLevel.PRACTICE,
        label="practice",
        n_rules=1,
        allowed_rule_types=(
            RuleType.CONSTANT_IN_ROW,
            RuleType.QUANTITATIVE_PROGRESSION,
        ),
        required_any_rule_types=(),
        single_attr_perturbation_prob=0.25,
    ),
    DifficultyLevel.EASY: LevelSpec(
        level=DifficultyLevel.EASY,
        label="easy",
        n_rules=1,
        allowed_rule_types=(
            RuleType.CONSTANT_IN_ROW,
            RuleType.QUANTITATIVE_PROGRESSION,
            RuleType.DISTRIBUTION_OF_THREE,
        ),
        required_any_rule_types=(),
        single_attr_perturbation_prob=0.40,
    ),
    DifficultyLevel.MEDIUM: LevelSpec(
        level=DifficultyLevel.MEDIUM,
        label="medium",
        n_rules=2,
        allowed_rule_types=(
            RuleType.CONSTANT_IN_ROW,
            RuleType.QUANTITATIVE_PROGRESSION,
            RuleType.DISTRIBUTION_OF_THREE,
            RuleType.ARITHMETIC,
        ),
        required_any_rule_types=(),
        single_attr_perturbation_prob=0.55,
    ),
    DifficultyLevel.HARD: LevelSpec(
        level=DifficultyLevel.HARD,
        label="hard",
        n_rules=3,
        allowed_rule_types=(
            RuleType.CONSTANT_IN_ROW,
            RuleType.QUANTITATIVE_PROGRESSION,
            RuleType.DISTRIBUTION_OF_THREE,
            RuleType.ARITHMETIC,
        ),
        required_any_rule_types=(
            RuleType.DISTRIBUTION_OF_THREE,
            RuleType.ARITHMETIC,
        ),
        single_attr_perturbation_prob=0.75,
    ),
    DifficultyLevel.VERY_HARD: LevelSpec(
        level=DifficultyLevel.VERY_HARD,
        label="very_hard",
        n_rules=4,
        allowed_rule_types=(
            RuleType.CONSTANT_IN_ROW,
            RuleType.QUANTITATIVE_PROGRESSION,
            RuleType.DISTRIBUTION_OF_THREE,
            RuleType.ARITHMETIC,
        ),
        required_any_rule_types=(
            RuleType.DISTRIBUTION_OF_THREE,
            RuleType.ARITHMETIC,
        ),
        single_attr_perturbation_prob=0.90,
    ),
}
