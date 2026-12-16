"""Central configuration: attribute domains, rule weights, and difficulty levels.

All domain bounds and model weights live here so nothing is hard-coded elsewhere.

Theory references:
- Carpenter, Just & Shell (1990) - rule taxonomy and working-memory load.
- Embretson (1998) - predicting item difficulty from explicit design features.
- Matzen et al. (2010) - systematic generation of 3x3 matrices and distractors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum
from types import MappingProxyType
from typing import Final, TypeAlias

# str for shapes, int for ordinal levels/angles, frozenset[str] for future pattern overlays.
AttributeValue: TypeAlias = str | int | frozenset[str]

GENERATOR_VERSION: Final[str] = "0.1.0"

# Grid and option layout
GRID_ROWS: Final[int] = 3
GRID_COLS: Final[int] = 3
ROW_LENGTH: Final[int] = GRID_COLS
MISSING_CELL_POS: Final[tuple[int, int]] = (GRID_ROWS - 1, GRID_COLS - 1)
PARTIAL_ROW_LENGTH: Final[int] = GRID_COLS - 1
NUM_TOTAL_CELLS: Final[int] = GRID_ROWS * GRID_COLS
NUM_VISIBLE_CELLS: Final[int] = NUM_TOTAL_CELLS - 1

NUM_OPTIONS: Final[int] = 8
NUM_DISTRACTORS: Final[int] = NUM_OPTIONS - 1

MIN_RULES_PER_ITEM: Final[int] = 1
MAX_RULES_PER_ITEM: Final[int] = 4
DISTRIBUTION_SUBSET_SIZE: Final[int] = 3
MIN_DISTINCT_ROWS_FOR_CONSTANT: Final[int] = 2


class AttributeKind(str, Enum):
    """How an attribute behaves: unordered categories, ordered steps, or set patterns."""

    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"
    PATTERN = "pattern"  # reserved for XOR/AND overlay attributes


class AttributeName(str, Enum):
    """Core v1 figure attributes."""

    SHAPE = "shape"
    SIZE = "size"
    SHADE = "shade"
    COUNT = "count"
    ORIENTATION = "orientation"


SHAPES: Final[tuple[str, ...]] = (
    "triangle",
    "square",
    "pentagon",
    "hexagon",
    "circle",
)

# Rotating a circle doesn't change how it looks, so we lock circles to 0 degrees
# and exclude them whenever an orientation rule is active.
NON_ORIENTABLE_SHAPES: Final[frozenset[str]] = frozenset({"circle"})
ORIENTABLE_SHAPES: Final[tuple[str, ...]] = tuple(
    s for s in SHAPES if s not in NON_ORIENTABLE_SHAPES
)

# Size and count start at 1 rather than 0 so cell1 +/- cell2 maps cleanly onto
# physical size/count addition, and we never get (0, 0, 0) satisfying both
# constant-in-row and arithmetic at the same time.
SIZES: Final[tuple[int, ...]] = (1, 2, 3)
SHADES: Final[tuple[int, ...]] = (0, 1, 2, 3)
COUNTS: Final[tuple[int, ...]] = (1, 2, 3, 4)
ORIENTATIONS: Final[tuple[int, ...]] = (0, 45, 90, 135)
DEFAULT_ORIENTATION: Final[int] = 0

# Pure greyscale fills so colour-blindness never affects contrast.
# Level 3 stays slightly lighter than #000000 so black strokes remain visible.
SHADE_GREYSCALE_FILLS: Final[Mapping[int, str]] = MappingProxyType(
    {
        0: "#FFFFFF",
        1: "#C2C2C2",
        2: "#7A7A7A",
        3: "#2B2B2B",
    }
)

# Non-wrapping index steps for ordinal progressions. Steps of +/-2 only fit
# when the domain has at least 5 levels (start + 2*step < len(domain)).
ALLOWED_PROGRESSION_STEPS: Final[tuple[int, ...]] = (-2, -1, 1, 2)
ARITHMETIC_OPERATORS: Final[tuple[str, ...]] = ("+", "-")


def is_exact_domain_member(value: object, domain: Sequence[AttributeValue]) -> bool:
    """Check membership without letting bool pass as int (True == 1 in Python)."""
    return any(type(value) is type(candidate) and value == candidate for candidate in domain)


@dataclass(frozen=True)
class AttributeSpec:
    """Definition and allowed values for a single figure attribute."""

    name: str
    kind: AttributeKind
    domain: tuple[AttributeValue, ...]
    supports_arithmetic: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("AttributeSpec.name must be non-empty.")
        if len(self.domain) < DISTRIBUTION_SUBSET_SIZE:
            raise ValueError(
                f"Attribute {self.name!r} domain must have at least "
                f"{DISTRIBUTION_SUBSET_SIZE} distinct values, got {len(self.domain)}."
            )
        unique_typed = {(type(v), v) for v in self.domain}
        if len(unique_typed) != len(self.domain):
            raise ValueError(f"Attribute {self.name!r} domain contains duplicate values.")
        if any(isinstance(v, bool) for v in self.domain):
            raise ValueError(f"Attribute {self.name!r} domain must not use bool values.")
        if self.supports_arithmetic:
            if self.kind is not AttributeKind.ORDINAL:
                raise ValueError(
                    f"Arithmetic attribute {self.name!r} must have kind ORDINAL, "
                    f"got {self.kind.value!r}."
                )
            if not all(type(v) is int for v in self.domain):
                raise ValueError(
                    f"Arithmetic attribute {self.name!r} domain must contain only integers."
                )


ATTRIBUTE_ORDER: Final[tuple[AttributeName, ...]] = (
    AttributeName.SHAPE,
    AttributeName.SIZE,
    AttributeName.SHADE,
    AttributeName.COUNT,
    AttributeName.ORIENTATION,
)

ATTRIBUTE_SPECS: Final[Mapping[str, AttributeSpec]] = MappingProxyType(
    {
        AttributeName.SHAPE.value: AttributeSpec(
            name=AttributeName.SHAPE.value,
            kind=AttributeKind.CATEGORICAL,
            domain=SHAPES,
            supports_arithmetic=False,
            description="Polygon or circle outline.",
        ),
        AttributeName.SIZE.value: AttributeSpec(
            name=AttributeName.SIZE.value,
            kind=AttributeKind.ORDINAL,
            domain=SIZES,
            supports_arithmetic=True,
            description="Relative scale inside the cell (1=small, 2=medium, 3=large).",
        ),
        AttributeName.SHADE.value: AttributeSpec(
            name=AttributeName.SHADE.value,
            kind=AttributeKind.ORDINAL,
            domain=SHADES,
            supports_arithmetic=False,
            description="Greyscale fill level (0=white through 3=dark grey).",
        ),
        AttributeName.COUNT.value: AttributeSpec(
            name=AttributeName.COUNT.value,
            kind=AttributeKind.ORDINAL,
            domain=COUNTS,
            supports_arithmetic=True,
            description="Number of copies placed in a fixed layout within the cell.",
        ),
        AttributeName.ORIENTATION.value: AttributeSpec(
            name=AttributeName.ORIENTATION.value,
            kind=AttributeKind.ORDINAL,
            domain=ORIENTATIONS,
            supports_arithmetic=False,
            description="Clockwise rotation in degrees (non-circle shapes only).",
        ),
    }
)


def get_attribute_spec(attribute: str | AttributeName | AttributeSpec) -> AttributeSpec:
    """Look up an AttributeSpec by name/enum, or pass one through unchanged."""
    if isinstance(attribute, AttributeSpec):
        return attribute
    key = attribute.value if isinstance(attribute, AttributeName) else attribute
    if key not in ATTRIBUTE_SPECS:
        raise KeyError(f"Unknown attribute {key!r}. Registered: {tuple(ATTRIBUTE_SPECS)}")
    return ATTRIBUTE_SPECS[key]


class RuleType(str, Enum):
    """Row-wise rule types from Carpenter, Just & Shell (1990)."""

    CONSTANT_IN_ROW = "constant_in_row"
    QUANTITATIVE_PROGRESSION = "quantitative_progression"
    DISTRIBUTION_OF_THREE = "distribution_of_three"
    ARITHMETIC = "arithmetic"


# Ordering follows Carpenter, Just & Shell (1990): identity matching is easiest,
# followed by steady progression, tracking a set of three values, and mental +/-.
# Exact numbers are initial guesses - to be calibrated empirically against pilot data.
RULE_WEIGHTS: Final[Mapping[RuleType, float]] = MappingProxyType(
    {
        RuleType.CONSTANT_IN_ROW: 1.0,  # initial guess - to be calibrated empirically
        RuleType.QUANTITATIVE_PROGRESSION: 1.8,  # initial guess - to be calibrated empirically
        RuleType.DISTRIBUTION_OF_THREE: 2.5,  # initial guess - to be calibrated empirically
        RuleType.ARITHMETIC: 3.0,  # initial guess - to be calibrated empirically
    }
)


@dataclass(frozen=True)
class DifficultyModelWeights:
    """Feature weights for the linear difficulty prediction model (Embretson, 1998).

    predicted_difficulty = sum(rule.weight for rule in rules)
                           + n_rules_coeff * n_rules
                           + attributes_varied_coeff * n_attributes_varied
                           + distractor_similarity_coeff * distractor_similarity
    """

    # Working-memory overhead per active rule (Carpenter et al., 1990); initial guess.
    n_rules_coeff: float = 0.8
    # Extra filtering cost per varying attribute (Embretson, 1998); initial guess.
    attributes_varied_coeff: float = 0.5
    # Cost of ruling out near-miss distractors (Matzen et al., 2010); initial guess.
    distractor_similarity_coeff: float = 1.5


DIFFICULTY_MODEL_WEIGHTS: Final[DifficultyModelWeights] = DifficultyModelWeights()


class DifficultyLevel(IntEnum):
    """Target difficulty bands (0 = practice through 4 = very hard)."""

    PRACTICE = 0
    EASY = 1
    MEDIUM = 2
    HARD = 3
    VERY_HARD = 4


@dataclass(frozen=True)
class LevelSpec:
    """Recipe for generating items at a given difficulty level."""

    level: DifficultyLevel
    label: str
    n_rules: int
    allowed_rule_types: tuple[RuleType, ...]
    required_any_rule_types: tuple[RuleType, ...]
    single_attr_perturbation_prob: float


LEVEL_SPECS: Final[Mapping[DifficultyLevel, LevelSpec]] = MappingProxyType(
    {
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
)
