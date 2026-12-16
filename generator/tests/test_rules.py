from __future__ import annotations

import random
from collections.abc import Sequence

import pytest
from hypothesis import given
from hypothesis import strategies as st

from matrixgen.config import (
    ATTRIBUTE_ORDER,
    ATTRIBUTE_SPECS,
    COUNTS,
    ORIENTATIONS,
    RULE_WEIGHTS,
    SHAPES,
    SIZES,
    AttributeKind,
    AttributeName,
    AttributeSpec,
    AttributeValue,
    RuleType,
    get_attribute_spec,
)
from matrixgen.rules import (
    ArithmeticRule,
    BinaryCellRule,
    ConstantInRow,
    DistributionOfThree,
    QuantitativeProgression,
)

SCALE_5_SPEC = AttributeSpec(
    name="scale_5",
    kind=AttributeKind.ORDINAL,
    domain=(1, 2, 3, 4, 5),
    supports_arithmetic=True,
)
RANK_6_SPEC = AttributeSpec(
    name="rank_6",
    kind=AttributeKind.ORDINAL,
    domain=("r1", "r2", "r3", "r4", "r5", "r6"),
)
OVERLAY_SPEC = AttributeSpec(
    name="overlay",
    kind=AttributeKind.PATTERN,
    domain=(
        frozenset(),
        frozenset({"h"}),
        frozenset({"v"}),
        frozenset({"h", "v"}),
    ),
)


class TestConstantInRow:
    def test_applicability(self) -> None:
        rule = ConstantInRow()
        assert rule.rule_type is RuleType.CONSTANT_IN_ROW
        assert rule.weight == RULE_WEIGHTS[RuleType.CONSTANT_IN_ROW]
        assert rule.params() == {}
        for attr in ATTRIBUTE_ORDER:
            assert rule.applies_to(attr) is True
        assert rule.applies_to(OVERLAY_SPEC) is True

    def test_row_consistency(self) -> None:
        rule = ConstantInRow()
        assert rule.consistent(("triangle", "triangle", "triangle"), SHAPES) is True
        assert rule.consistent((2, 2, 2), SIZES) is True
        assert rule.consistent(("triangle", "square", "triangle"), SHAPES) is False
        assert rule.consistent(("octagon", "octagon", "octagon"), SHAPES) is False
        assert rule.consistent(("triangle", "triangle")) is False
        assert rule.consistent((True, True, True)) is False
        assert rule.consistent((1, True, 1)) is False

    def test_matrix_varies_across_rows(self) -> None:
        rule = ConstantInRow()
        rng = random.Random(101)
        for attr in ATTRIBUTE_ORDER:
            domain = ATTRIBUTE_SPECS[attr.value].domain
            grid = rule.generate_matrix_values(rng, domain)
            assert rule.consistent_matrix(grid, domain) is True
            assert rule.consistent_matrix((grid[0], grid[1], grid[2][:2]), domain) is True
            assert len({row[0] for row in grid}) == 3

    def test_rejects_uniform_or_bad_matrices(self) -> None:
        rule = ConstantInRow()
        assert rule.consistent_matrix(((1, 1, 1), (1, 1, 1), (1, 1)), SIZES) is False
        assert rule.consistent_matrix(((1, 1, 1), (2, 2, 2), (3, 1)), SIZES) is False
        assert rule.consistent_matrix(((1, 1, 1), (2, 2, 2)), SIZES) is False
        assert rule.consistent_matrix(((1, 1, 1), (2, 2, 2), (3,)), SIZES) is False

    def test_small_and_invalid_domains(self) -> None:
        rule = ConstantInRow()
        rng = random.Random(7)
        row = rule.generate_row_values(rng, ("a", "b"))
        assert rule.consistent(row, ("a", "b")) is True
        grid = rule.generate_matrix_values(rng, ("a", "b"))
        assert rule.consistent_matrix(grid, ("a", "b")) is True
        assert rule.consistent_matrix((("a", "a", "a"), ("b", "b", "b"), ("a", "b", "a"))) is False
        assert rule.consistent_matrix((("a", "a", "a"), ("b", "b", "b"), (True, True))) is False
        assert (
            rule.consistent_matrix((("a", "a", "a"), ("b", "b", "b"), ("c", "c")), ("a", "b"))
            is False
        )

        with pytest.raises(ValueError, match="at least 2"):
            rule.generate_matrix_values(rng, ("only_one",))
        with pytest.raises(ValueError, match="empty"):
            rule.generate_row_values(rng, ())
        with pytest.raises(ValueError, match="boolean"):
            rule.generate_row_values(rng, (True, False))
        with pytest.raises(ValueError, match="duplicates"):
            rule.generate_row_values(rng, (1, 1, 2))


class TestQuantitativeProgression:
    def test_applicability_and_step_bounds(self) -> None:
        rule = QuantitativeProgression()
        assert rule.rule_type is RuleType.QUANTITATIVE_PROGRESSION
        assert rule.weight == RULE_WEIGHTS[RuleType.QUANTITATIVE_PROGRESSION]
        assert rule.applies_to(AttributeName.SHAPE) is False
        assert rule.applies_to(OVERLAY_SPEC) is False
        for attr in (
            AttributeName.SIZE,
            AttributeName.SHADE,
            AttributeName.COUNT,
            AttributeName.ORIENTATION,
        ):
            assert rule.applies_to(attr) is True

        plus_two = QuantitativeProgression(step=2)
        minus_two = QuantitativeProgression(step=-2)
        assert plus_two.params() == {"step": 2}
        assert plus_two.applies_to(AttributeName.SIZE) is False
        assert plus_two.applies_to(AttributeName.COUNT) is False
        assert plus_two.applies_to(AttributeName.ORIENTATION) is False
        assert plus_two.applies_to(SCALE_5_SPEC) is True
        assert minus_two.applies_to(SCALE_5_SPEC) is True
        assert plus_two.applies_to(RANK_6_SPEC) is True

    def test_bad_init_args(self) -> None:
        with pytest.raises(ValueError):
            QuantitativeProgression(step=0)
        with pytest.raises(ValueError):
            QuantitativeProgression(step=3)
        with pytest.raises(ValueError):
            QuantitativeProgression(step=True)
        with pytest.raises(ValueError, match="does not fit"):
            QuantitativeProgression(step=2, domain=COUNTS)

    def test_row_consistency(self) -> None:
        rule = QuantitativeProgression()
        assert rule.consistent((1, 2, 3), SIZES) is True
        assert rule.consistent((3, 2, 1), SIZES) is True
        assert rule.consistent((2, 3, 4), COUNTS) is True
        assert rule.consistent((2, 3, 1), SIZES) is False
        assert rule.consistent((3, 4, 1), COUNTS) is False
        assert rule.consistent((2, 2, 2), SIZES) is False
        assert rule.consistent((1, 2, 4), COUNTS) is False
        assert rule.consistent((1, 3, 5), COUNTS) is False

        assert rule.consistent((1, 3, 5), SCALE_5_SPEC.domain) is True
        assert rule.consistent((5, 3, 1), SCALE_5_SPEC.domain) is True

        bound = QuantitativeProgression(step=2, domain=RANK_6_SPEC.domain)
        assert bound.consistent(("r1", "r3", "r5")) is True
        assert bound.consistent(("r2", "r4", "r6")) is True
        assert bound.consistent(("r1", "r2", "r3")) is False

    def test_orientation_angles(self) -> None:
        rule = QuantitativeProgression()
        assert rule.consistent((0, 45, 90), ORIENTATIONS) is True
        assert rule.consistent((135, 90, 45), ORIENTATIONS) is True
        assert rule.consistent((0, 45, 90)) is True
        assert rule.consistent((45, 90, 135)) is True
        assert rule.consistent((0, 90, 180)) is False

    def test_matrix_shared_step_and_bounds(self) -> None:
        rule = QuantitativeProgression()
        assert rule.consistent_matrix(((1, 2, 3), (2, 3, 4), (1, 2)), COUNTS) is True
        assert rule.consistent_matrix(((1, 2, 3), (4, 3, 2), (1, 2)), COUNTS) is False
        assert rule.consistent_matrix(((1, 2, 3), (2, 3, 4), (3, 4)), COUNTS) is False

    def test_domain_too_small_for_step(self) -> None:
        rng = random.Random(12)
        step2 = QuantitativeProgression(step=2)
        assert step2.step == 2
        with pytest.raises(ValueError, match="No valid progression step"):
            step2.generate_row_values(rng, COUNTS)
        with pytest.raises(ValueError, match="No valid progression step"):
            step2.generate_matrix_values(rng, SIZES)

        step1 = QuantitativeProgression(step=1)
        assert step1.generate_row_values(rng, SIZES) == (1, 2, 3)
        assert step1.generate_matrix_values(rng, SIZES) == ((1, 2, 3), (1, 2, 3), (1, 2, 3))

        assert step1.consistent((1, 2)) is False
        assert step1.consistent((True, False, True)) is False
        assert step1.consistent(("a", "b", "c")) is False
        assert step1.consistent((0, 45, 135)) is False
        assert step1.consistent_matrix(((0, 45, 90), (45, 90, 135), (90, 135))) is False
        assert step1.consistent_matrix(((1, 2, 3), (1, 2, 3))) is False
        assert step1.consistent_matrix(((1, 2), (1, 2, 3), (1, 2))) is False
        assert step1.consistent_matrix(((1, 2, 3), (1, 2, 3), (1,))) is False


class TestDistributionOfThree:
    def test_applicability_and_subsets(self) -> None:
        rule = DistributionOfThree()
        assert rule.rule_type is RuleType.DISTRIBUTION_OF_THREE
        assert rule.weight == RULE_WEIGHTS[RuleType.DISTRIBUTION_OF_THREE]
        for attr in ATTRIBUTE_ORDER:
            assert rule.applies_to(attr) is True
        assert rule.applies_to(OVERLAY_SPEC) is True

        sub = DistributionOfThree(subset=("triangle", "square", "circle"))
        assert sub.applies_to(AttributeName.SHAPE) is True
        assert sub.applies_to(AttributeName.SIZE) is False
        assert sub.params() == {"subset": ["triangle", "square", "circle"]}

        with pytest.raises(ValueError, match="3 values"):
            DistributionOfThree(subset=("triangle", "square"))

    def test_generates_latin_squares(self) -> None:
        rule = DistributionOfThree()
        rng = random.Random(2026)
        for _ in range(30):
            grid = rule.generate_matrix_values(rng, SHAPES)
            assert rule.consistent_matrix(grid, SHAPES) is True
            assert rule.consistent_matrix((grid[0], grid[1], grid[2][:2]), SHAPES) is True
            symbols = set(grid[0])
            assert len(symbols) == 3
            assert set(grid[1]) == symbols and set(grid[2]) == symbols
            for col in range(3):
                assert {grid[0][col], grid[1][col], grid[2][col]} == symbols

    def test_rejects_non_cyclic_and_duplicate_rows(self) -> None:
        rule = DistributionOfThree()
        assert (
            rule.consistent_matrix(
                (
                    ("triangle", "square", "circle"),
                    ("triangle", "square", "circle"),
                    ("square", "circle"),
                ),
                SHAPES,
            )
            is False
        )
        assert (
            rule.consistent_matrix(
                (
                    ("triangle", "square", "circle"),
                    ("triangle", "circle", "square"),
                    ("square", "circle"),
                ),
                SHAPES,
            )
            is False
        )

        bound = DistributionOfThree(subset=(1, 2, 3))
        assert bound.subset == (1, 2, 3)
        assert bound.consistent((1, 2, 3), COUNTS) is True
        assert bound.consistent((2, 3, 1), COUNTS) is True
        assert bound.consistent((1, 3, 2), COUNTS) is False
        assert bound.consistent((1, 2, 4), COUNTS) is False
        assert bound.consistent((1, 2)) is False
        assert bound.consistent((1, 2, 5), COUNTS) is False

        rng = random.Random(55)
        assert bound.consistent(bound.generate_row_values(rng, COUNTS), COUNTS) is True
        assert len(DistributionOfThree(subset=OVERLAY_SPEC.domain[:3]).params()["subset"]) == 3

        with pytest.raises(ValueError, match="at least 3"):
            DistributionOfThree().generate_row_values(rng, (1, 2))
        with pytest.raises(ValueError, match="not in domain"):
            bound.generate_row_values(rng, SHAPES)

        assert bound.consistent_matrix(((1, 2, 3), (2, 3, 1))) is False
        assert bound.consistent_matrix(((1, 2, 3), (2, 3, 1), (3, 1, 3)), COUNTS) is False
        assert bound.consistent_matrix(((1, 2, 3), (2, 3, 1), (3, True)), COUNTS) is False
        assert bound.consistent_matrix(((1, 2, 3), (2, 3, 1), (3, 9)), COUNTS) is False
        assert bound.consistent_matrix(((1, 2, 3), (2, 3, 1), (3,)), COUNTS) is False


class TestArithmeticRule:
    def test_applicability(self) -> None:
        rule = ArithmeticRule()
        assert rule.rule_type is RuleType.ARITHMETIC
        assert rule.weight == RULE_WEIGHTS[RuleType.ARITHMETIC]
        assert rule.applies_to(AttributeName.COUNT) is True
        assert rule.applies_to(AttributeName.SIZE) is True
        assert rule.applies_to(AttributeName.SHAPE) is False
        assert rule.applies_to(AttributeName.SHADE) is False
        assert rule.applies_to(AttributeName.ORIENTATION) is False
        assert rule.applies_to(OVERLAY_SPEC) is False

        with pytest.raises(ValueError, match="Invalid operator"):
            ArithmeticRule(operator="*")

    def test_valid_triples_and_domain_bounds(self) -> None:
        add_rule = ArithmeticRule("+")
        sub_rule = ArithmeticRule("-")
        assert add_rule.params() == {"operator": "+"}

        assert set(add_rule.valid_triples(SIZES)) == {(1, 1, 2), (1, 2, 3), (2, 1, 3)}
        assert set(sub_rule.valid_triples(SIZES)) == {(2, 1, 1), (3, 1, 2), (3, 2, 1)}
        assert set(add_rule.valid_triples(COUNTS)) == {
            (1, 1, 2),
            (1, 2, 3),
            (2, 1, 3),
            (1, 3, 4),
            (2, 2, 4),
            (3, 1, 4),
        }
        assert set(sub_rule.valid_triples(COUNTS)) == {
            (2, 1, 1),
            (3, 1, 2),
            (3, 2, 1),
            (4, 1, 3),
            (4, 2, 2),
            (4, 3, 1),
        }

        assert add_rule.consistent((2, 3, 5), COUNTS) is False
        assert sub_rule.consistent((2, 2, 0), COUNTS) is False
        assert sub_rule.consistent((1, 2, -1), COUNTS) is False

    def test_matrix_operator_consistency(self) -> None:
        rule = ArithmeticRule()
        assert rule.consistent_matrix(((1, 1, 2), (2, 1, 3), (2, 2)), COUNTS) is True
        assert rule.consistent_matrix(((4, 1, 3), (3, 2, 1), (4, 2)), COUNTS) is True
        assert rule.consistent_matrix(((1, 1, 2), (3, 1, 2), (2, 1)), COUNTS) is False
        assert rule.consistent_matrix(((1, 1, 2), (2, 1, 3), (2, 3)), COUNTS) is False

    def test_distinct_triples_avoid_other_rules(self) -> None:
        rng = random.Random(99)
        const = ConstantInRow()
        prog = QuantitativeProgression()
        dist = DistributionOfThree()

        for op in ("+", "-", None):
            rule = ArithmeticRule(op)
            for domain in (SIZES, COUNTS):
                for _ in range(25):
                    grid = rule.generate_matrix_values(rng, domain)
                    partial = (grid[0], grid[1], grid[2][:2])
                    assert rule.consistent_matrix(grid, domain) is True
                    assert rule.consistent_matrix(partial, domain) is True
                    assert const.consistent_matrix(partial, domain) is False
                    assert prog.consistent_matrix(partial, domain) is False
                    assert dist.consistent_matrix(partial, domain) is False

    def test_edge_cases_and_gapped_domain(self) -> None:
        gapped = AttributeSpec(
            name="gapped",
            kind=AttributeKind.ORDINAL,
            domain=(10, 25, 60),
            supports_arithmetic=True,
        )
        rule = ArithmeticRule()
        assert rule.operator is None
        assert len(rule.valid_triples(COUNTS)) == 12
        assert rule.applies_to(gapped) is False
        with pytest.raises(RuntimeError):
            rule.combine(1, 2)
        with pytest.raises(ValueError):
            rule.generate_row_values(random.Random(1), gapped.domain)
        with pytest.raises(ValueError):
            rule.generate_matrix_values(random.Random(1), gapped.domain)

        add = ArithmeticRule("+")
        assert add.operator == "+"
        rng = random.Random(8)
        assert add.consistent(add.generate_row_values(rng, COUNTS), COUNTS) is True
        assert rule.consistent(rule.generate_row_values(rng, COUNTS), COUNTS) is True
        assert add.generate_matrix_values(rng, (1, 2)) == ((1, 1, 2), (1, 1, 2), (1, 1, 2))
        assert add.consistent(("a", "b", "c")) is False
        assert add.consistent((1, 1)) is False
        assert add.consistent_matrix(((1, 1, 2), (1, 1, 2))) is False
        assert add.consistent_matrix(((1, 1, 2), (1, 1, 2), (1, True)), COUNTS) is False
        assert add.consistent_matrix(((1, 1, 2), (1, 1, 2), (1, 9)), COUNTS) is False
        assert add.consistent_matrix(((1, 1, 2), (1, 1, 2), ("a", "b"))) is False
        assert add.consistent_matrix(((1, 1, 2), (1, 1, 2), (1,)), COUNTS) is False


class TestBinaryRuleAndProperties:
    def test_custom_binary_pattern_rule(self) -> None:
        class XorOverlayRule(BinaryCellRule):
            @property
            def rule_type(self) -> RuleType:
                return RuleType.ARITHMETIC

            def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool:
                return get_attribute_spec(attribute).kind is AttributeKind.PATTERN

            def combine(
                self, first: AttributeValue, second: AttributeValue
            ) -> AttributeValue | None:
                if isinstance(first, frozenset) and isinstance(second, frozenset):
                    return first ^ second
                return None

        xor_rule = XorOverlayRule()
        assert xor_rule.applies_to(OVERLAY_SPEC) is True
        assert xor_rule.applies_to(AttributeName.SHAPE) is False

        grid = xor_rule.generate_matrix_values(random.Random(42), OVERLAY_SPEC.domain)
        assert xor_rule.consistent_matrix(grid, OVERLAY_SPEC.domain) is True
        assert (
            xor_rule.consistent(
                (frozenset({"h"}), frozenset({"v"}), frozenset({"h", "v"})),
                OVERLAY_SPEC.domain,
            )
            is True
        )

    @given(seed=st.integers(min_value=0, max_value=100_000))
    def test_seed_reproducibility_and_consistency(self, seed: int) -> None:
        cases: list[
            tuple[
                ConstantInRow | QuantitativeProgression | DistributionOfThree | ArithmeticRule,
                Sequence[AttributeValue],
            ]
        ] = [
            (ConstantInRow(), SHAPES),
            (QuantitativeProgression(), COUNTS),
            (QuantitativeProgression(), ORIENTATIONS),
            (QuantitativeProgression(step=2), SCALE_5_SPEC.domain),
            (DistributionOfThree(), SHAPES),
            (ArithmeticRule(), COUNTS),
            (ArithmeticRule(), SIZES),
        ]
        for rule, domain in cases:
            first = rule.generate_matrix_values(random.Random(seed), domain)
            second = rule.generate_matrix_values(random.Random(seed), domain)
            assert first == second
            assert rule.consistent_matrix(first, domain) is True
            assert rule.consistent_matrix((first[0], first[1], first[2][:2]), domain) is True
            for row in first:
                assert rule.consistent(row, domain) is True
