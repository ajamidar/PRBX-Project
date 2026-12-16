"""Offline rule-based generator for 3x3 Raven-style matrix reasoning items."""

from __future__ import annotations

from matrixgen.config import (
    ATTRIBUTE_ORDER,
    ATTRIBUTE_SPECS,
    DIFFICULTY_MODEL_WEIGHTS,
    GENERATOR_VERSION,
    LEVEL_SPECS,
    RULE_WEIGHTS,
    AttributeKind,
    AttributeName,
    AttributeSpec,
    AttributeValue,
    DifficultyLevel,
    RuleType,
)
from matrixgen.model import (
    AppliedRuleInfo,
    Cell,
    DifficultyFeatures,
    Element,
    Item,
    Matrix,
    Option,
    VerificationInfo,
)
from matrixgen.rules import (
    ArithmeticRule,
    BinaryCellRule,
    ConstantInRow,
    DistributionOfThree,
    QuantitativeProgression,
    Rule,
)

__version__ = GENERATOR_VERSION

__all__ = [
    "ATTRIBUTE_ORDER",
    "ATTRIBUTE_SPECS",
    "DIFFICULTY_MODEL_WEIGHTS",
    "GENERATOR_VERSION",
    "LEVEL_SPECS",
    "RULE_WEIGHTS",
    "AppliedRuleInfo",
    "ArithmeticRule",
    "AttributeKind",
    "AttributeName",
    "AttributeSpec",
    "AttributeValue",
    "BinaryCellRule",
    "Cell",
    "ConstantInRow",
    "DifficultyFeatures",
    "DifficultyLevel",
    "DistributionOfThree",
    "Element",
    "Item",
    "Matrix",
    "Option",
    "QuantitativeProgression",
    "Rule",
    "RuleType",
    "VerificationInfo",
]
