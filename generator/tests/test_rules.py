"""Unit and Hypothesis tests for the four v1 rules and BinaryCellRule."""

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
)
from matrixgen.rules import (
    ArithmeticRule,
    BinaryCellRule,
    ConstantInRow,
    DistributionOfThree,
    QuantitativeProgression,
)

# Extra domains for exercising >=5-level progressions and pattern rules.
EXTENDED_ORDINAL_5 = AttributeSpec(
    name="scale_5",
    kind=AttributeKind.ORDINAL,
    domain=(1, 2, 3, 4, 5),
    supports_arithmetic=True,
)
EXTENDED_ORDINAL_6_LABELS = AttributeSpec(
    name="rank_6",
    kind=AttributeKind.ORDINAL,
    domain=("r1", "r2", "r3", "r4", "r5", "r6"),
    supports_arithmetic=False,
)
PATTERN_SPEC = AttributeSpec(
    name="line_overlay",
    kind=AttributeKind.PATTERN,
    domain=(
        frozenset(),
        frozenset({"h"}),
        frozenset({"v"}),
        frozenset({"h", "v"}),
    ),
    supports_arithmetic=False,
)


class TestConstantInRow:
    def test_metadata_and_applicability(self) -> None:
        rule = ConstantInRow()
        assert rule.rule_type is RuleType.CONSTANT_IN_ROW
        assert rule.weight == RULE_WEIGHTS[RuleType.CONSTANT_IN_ROW]
        assert rule.params() == {}
        for attr in ATTRIBUTE_ORDER:
            assert rule.applies_to(attr) is True
        assert rule.applies_to(PATTERN_SPEC) is True

    def test_single_row_consistency_and_edge_cases(self) -> None:
        rule = ConstantInRow()
        assert rule.consistent(("triangle", "triangle", "triangle"), SHAPES) is True
        assert rule.consistent((2, 2, 2), SIZES) is True
        assert rule.consistent(("triangle", "square", "triangle"), SHAPES) is False
        assert rule.consistent(("octagon", "octagon", "octagon"), SHAPES) is False
        assert rule.consistent(("triangle", "triangle")) is False
        assert rule.consistent((True, True, True)) is False
        assert rule.consistent((1, True, 1)) is False

    def test_matrix_generation_varies_across_rows(self) -> None:
        rule = ConstantInRow()
        rng = random.Random(101)
        for attr in ATTRIBUTE_ORDER:
            domain = ATTRIBUTE_SPECS[attr.value].domain
            matrix_vals = rule.generate_matrix_values(rng, domain)
            assert rule.consistent_matrix(matrix_vals, domain) is True
            # Row 3 with cell (2, 2) masked out should still pass.
            partial = (matrix_vals[0], matrix_vals[1], matrix_vals[2][:2])
            assert rule.consistent_matrix(partial, domain) is True
            assert len({row[0] for row in matrix_vals}) == 3

    def test_matrix_rejects_globally_identical_or_malformed_rows(self) -> None:
        rule = ConstantInRow()
        # If all 3 rows have the exact same value, the attribute isn't varying at all.
        assert rule.consistent_matrix(((1, 1, 1), (1, 1, 1), (1, 1)), SIZES) is False
        assert rule.consistent_matrix(((1, 1, 1), (2, 2, 2), (3, 1)), SIZES) is False
        assert rule.consistent_matrix(((1, 1, 1), (2, 2, 2)), SIZES) is False
        assert rule.consistent_matrix(((1, 1, 1), (2, 2, 2), (3,)), SIZES) is False

    def test_two_element_custom_domain_limit(self) -> None:
        rule = ConstantInRow()
        rng = random.Random(7)
        single_row = rule.generate_row_values(rng, ("a", "b"))
        assert rule.consistent(single_row, ("a", "b")) is True
        vals = rule.generate_matrix_values(rng, ("a", "b"))
        assert rule.consistent_matrix(vals, ("a", "b")) is True
        assert rule.consistent_matrix((("a", "a", "a"), ("b", "b", "b"), ("a", "b", "a"))) is False
        assert rule.consistent_matrix((("a", "a", "a"), ("b", "b", "b"), (True, True))) is False
        assert (
            rule.consistent_matrix((("a", "a", "a"), ("b", "b", "b"), ("c", "c")), ("a", "b"))
            is False
        )
        with pytest.raises(ValueError, match="at least 2"):
            rule.generate_matrix_values(rng, ("only_one",))
        with pytest.raises(ValueError, match="must not be empty"):
            rule.generate_row_values(rng, ())
        with pytest.raises(ValueError, match="boolean"):
            rule.generate_row_values(rng, (True, False))
        with pytest.raises(ValueError, match="duplicate"):
            rule.generate_row_values(rng, (1, 1, 2))


class TestQuantitativeProgression:
    def test_applicability_and_step_domain_limits(self) -> None:
        any_step = QuantitativeProgression()
        assert any_step.rule_type is RuleType.QUANTITATIVE_PROGRESSION
        assert any_step.weight == RULE_WEIGHTS[RuleType.QUANTITATIVE_PROGRESSION]
        assert any_step.applies_to(AttributeName.SHAPE) is False
        assert any_step.applies_to(PATTERN_SPEC) is False
        for ord_attr in (
            AttributeName.SIZE,
            AttributeName.SHADE,
            AttributeName.COUNT,
            AttributeName.ORIENTATION,
        ):
            assert any_step.applies_to(ord_attr) is True

        # Step +/-2 needs at least 5 levels so 3 cells fit without wrapping.
        step_plus_2 = QuantitativeProgression(step=2)
        step_minus_2 = QuantitativeProgression(step=-2)
        assert step_plus_2.params() == {"step": 2}
        assert step_plus_2.applies_to(AttributeName.SIZE) is False
        assert step_plus_2.applies_to(AttributeName.COUNT) is False
        assert step_plus_2.applies_to(AttributeName.ORIENTATION) is False
        assert step_plus_2.applies_to(EXTENDED_ORDINAL_5) is True
        assert step_minus_2.applies_to(EXTENDED_ORDINAL_5) is True
        assert step_plus_2.applies_to(EXTENDED_ORDINAL_6_LABELS) is True

    def test_invalid_constructor_parameters(self) -> None:
        with pytest.raises(ValueError, match="Progression step"):
            QuantitativeProgression(step=0)
        with pytest.raises(ValueError, match="Progression step"):
            QuantitativeProgression(step=3)
        with pytest.raises(ValueError, match="Progression step"):
            QuantitativeProgression(step=True)
        with pytest.raises(ValueError, match="cannot accommodate"):
            QuantitativeProgression(step=2, domain=COUNTS)

    def test_row_consistency_and_no_wraparound(self) -> None:
        rule = QuantitativeProgression()
        assert rule.consistent((1, 2, 3), SIZES) is True
        assert rule.consistent((3, 2, 1), SIZES) is True
        assert rule.consistent((2, 3, 4), COUNTS) is True

        # Wrap-around looks like a cyclic permutation, so progression rejects it.
        assert rule.consistent((2, 3, 1), SIZES) is False
        assert rule.consistent((3, 4, 1), COUNTS) is False
        assert rule.consistent((2, 2, 2), SIZES) is False
        assert rule.consistent((1, 2, 4), COUNTS) is False
        assert rule.consistent((1, 3, 5), COUNTS) is False

        assert rule.consistent((1, 3, 5), EXTENDED_ORDINAL_5.domain) is True
        assert rule.consistent((5, 3, 1), EXTENDED_ORDINAL_5.domain) is True

        bound_labels = QuantitativeProgression(step=2, domain=EXTENDED_ORDINAL_6_LABELS.domain)
        assert bound_labels.consistent(("r1", "r3", "r5")) is True
        assert bound_labels.consistent(("r2", "r4", "r6")) is True
        assert bound_labels.consistent(("r1", "r2", "r3")) is False

    def test_orientation_angle_progression_bound_and_unbound(self) -> None:
        rule = QuantitativeProgression()
        assert rule.consistent((0, 45, 90), ORIENTATIONS) is True
        assert rule.consistent((135, 90, 45), ORIENTATIONS) is True
        assert rule.consistent((0, 45, 90)) is True
        assert rule.consistent((45, 90, 135)) is True
        assert rule.consistent((0, 90, 180)) is False

    def test_matrix_consistency_requires_shared_step_and_in_bounds_completion(self) -> None:
        rule = QuantitativeProgression()
        assert rule.consistent_matrix(((1, 2, 3), (2, 3, 4), (1, 2)), COUNTS) is True
        # Flipping between +1 and -1 mid-matrix shouldn't count as a consistent rule.
        assert rule.consistent_matrix(((1, 2, 3), (4, 3, 2), (1, 2)), COUNTS) is False
        # (3, 4) with step +1 would predict 5, which overflows COUNTS.
        assert rule.consistent_matrix(((1, 2, 3), (2, 3, 4), (3, 4)), COUNTS) is False

    def test_generation_fails_cleanly_when_domain_too_small_for_step(self) -> None:
        rng = random.Random(12)
        rule_step2 = QuantitativeProgression(step=2)
        assert rule_step2.step == 2
        with pytest.raises(ValueError, match="No permitted progression steps"):
            rule_step2.generate_row_values(rng, COUNTS)
        with pytest.raises(ValueError, match="No permitted progression steps"):
            rule_step2.generate_matrix_values(rng, SIZES)

        rule_step1 = QuantitativeProgression(step=1)
        row = rule_step1.generate_row_values(rng, SIZES)
        assert row == (1, 2, 3)
        mat_len3 = rule_step1.generate_matrix_values(rng, SIZES)
        assert mat_len3 == ((1, 2, 3), (1, 2, 3), (1, 2, 3))

        assert rule_step1.consistent((1, 2)) is False
        assert rule_step1.consistent((True, False, True)) is False
        assert rule_step1.consistent(("a", "b", "c")) is False
        assert rule_step1.consistent((0, 45, 135)) is False
        assert rule_step1.consistent_matrix(((0, 45, 90), (45, 90, 135), (90, 135))) is False
        assert rule_step1.consistent_matrix(((1, 2, 3), (1, 2, 3))) is False
        assert rule_step1.consistent_matrix(((1, 2), (1, 2, 3), (1, 2))) is False
        assert rule_step1.consistent_matrix(((1, 2, 3), (1, 2, 3), (1,))) is False


class TestDistributionOfThree:
    def test_applicability_and_subset_validation(self) -> None:
        rule = DistributionOfThree()
        assert rule.rule_type is RuleType.DISTRIBUTION_OF_THREE
        assert rule.weight == RULE_WEIGHTS[RuleType.DISTRIBUTION_OF_THREE]
        for attr in ATTRIBUTE_ORDER:
            assert rule.applies_to(attr) is True
        assert rule.applies_to(PATTERN_SPEC) is True

        subset_rule = DistributionOfThree(subset=("triangle", "square", "circle"))
        assert subset_rule.applies_to(AttributeName.SHAPE) is True
        assert subset_rule.applies_to(AttributeName.SIZE) is False
        assert subset_rule.params() == {"subset": ["triangle", "square", "circle"]}

        with pytest.raises(ValueError, match="exactly 3"):
            DistributionOfThree(subset=("triangle", "square"))

    def test_matrix_forms_valid_3x3_latin_square(self) -> None:
        rule = DistributionOfThree()
        rng = random.Random(2026)
        for _ in range(30):
            grid = rule.generate_matrix_values(rng, SHAPES)
            assert rule.consistent_matrix(grid, SHAPES) is True
            assert rule.consistent_matrix((grid[0], grid[1], grid[2][:2]), SHAPES) is True
            row_sets = [set(row) for row in grid]
            assert len(row_sets[0]) == 3
            assert row_sets[0] == row_sets[1] == row_sets[2]
            for col_idx in range(3):
                col_vals = {grid[0][col_idx], grid[1][col_idx], grid[2][col_idx]}
                assert col_vals == row_sets[0]

    def test_rejects_non_cyclic_or_duplicate_permutations(self) -> None:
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
        # Swapping two elements instead of shifting cyclically repeats "triangle" in col 0.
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
        row = bound.generate_row_values(rng, COUNTS)
        assert bound.consistent(row, COUNTS) is True

        pattern_dist = DistributionOfThree(subset=PATTERN_SPEC.domain[:3])
        assert len(pattern_dist.params()["subset"]) == 3

        with pytest.raises(ValueError, match="at least 3"):
            DistributionOfThree().generate_row_values(rng, (1, 2))
        with pytest.raises(ValueError, match="not contained in domain"):
            bound.generate_row_values(rng, SHAPES)

        assert bound.consistent_matrix(((1, 2, 3), (2, 3, 1))) is False
        assert bound.consistent_matrix(((1, 2, 3), (2, 3, 1), (3, 1, 3)), COUNTS) is False
        assert bound.consistent_matrix(((1, 2, 3), (2, 3, 1), (3, True)), COUNTS) is False
        assert bound.consistent_matrix(((1, 2, 3), (2, 3, 1), (3, 9)), COUNTS) is False
        assert bound.consistent_matrix(((1, 2, 3), (2, 3, 1), (3,)), COUNTS) is False


class TestArithmeticRule:
    def test_applicability_restricted_to_additive_ordinals(self) -> None:
        rule = ArithmeticRule()
        assert rule.rule_type is RuleType.ARITHMETIC
        assert rule.weight == RULE_WEIGHTS[RuleType.ARITHMETIC]
        assert rule.applies_to(AttributeName.COUNT) is True
        assert rule.applies_to(AttributeName.SIZE) is True
        assert rule.applies_to(AttributeName.SHAPE) is False
        assert rule.applies_to(AttributeName.SHADE) is False
        assert rule.applies_to(AttributeName.ORIENTATION) is False
        assert rule.applies_to(PATTERN_SPEC) is False

        with pytest.raises(ValueError, match="ArithmeticRule operator"):
            ArithmeticRule(operator="*")

    def test_exact_valid_triples_respect_domain_limits(self) -> None:
        add_rule = ArithmeticRule(operator="+")
        sub_rule = ArithmeticRule(operator="-")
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

    def test_matrix_requires_uniform_operator_and_valid_missing_prediction(self) -> None:
        polymorphic = ArithmeticRule()
        assert polymorphic.consistent_matrix(((1, 1, 2), (2, 1, 3), (2, 2)), COUNTS) is True
        assert polymorphic.consistent_matrix(((4, 1, 3), (3, 2, 1), (4, 2)), COUNTS) is True
        # Mixing + in row 0 with - in row 1 leaves row 2 unsolvable.
        assert polymorphic.consistent_matrix(((1, 1, 2), (3, 1, 2), (2, 1)), COUNTS) is False
        # 2 + 3 = 5 doesn't fit in COUNTS.
        assert polymorphic.consistent_matrix(((1, 1, 2), (2, 1, 3), (2, 3)), COUNTS) is False

    def test_generated_arithmetic_matrices_never_collide_with_other_rules(self) -> None:
        rng = random.Random(99)
        const_rule = ConstantInRow()
        prog_rule = QuantitativeProgression()
        dist_rule = DistributionOfThree()

        for op in ("+", "-", None):
            rule = ArithmeticRule(operator=op)
            for domain in (SIZES, COUNTS):
                for _ in range(25):
                    grid = rule.generate_matrix_values(rng, domain)
                    assert rule.consistent_matrix(grid, domain) is True
                    partial = (grid[0], grid[1], grid[2][:2])
                    assert rule.consistent_matrix(partial, domain) is True
                    assert const_rule.consistent_matrix(partial, domain) is False
                    assert prog_rule.consistent_matrix(partial, domain) is False
                    assert dist_rule.consistent_matrix(partial, domain) is False

    def test_impossible_additive_domain_rejected(self) -> None:
        impossible_spec = AttributeSpec(
            name="gapped",
            kind=AttributeKind.ORDINAL,
            domain=(10, 25, 60),
            supports_arithmetic=True,
        )
        rule = ArithmeticRule()
        assert rule.operator is None
        assert len(rule.valid_triples(COUNTS)) == 12
        assert rule.applies_to(impossible_spec) is False
        with pytest.raises(RuntimeError, match="concrete operator"):
            rule.combine(1, 2)
        with pytest.raises(ValueError, match="no valid in-domain triples"):
            rule.generate_row_values(random.Random(1), impossible_spec.domain)
        with pytest.raises(ValueError, match="no valid in-domain triples"):
            rule.generate_matrix_values(random.Random(1), impossible_spec.domain)

        bound_add = ArithmeticRule(operator="+")
        assert bound_add.operator == "+"
        rng = random.Random(8)
        assert bound_add.consistent(bound_add.generate_row_values(rng, COUNTS), COUNTS) is True
        assert rule.consistent(rule.generate_row_values(rng, COUNTS), COUNTS) is True

        # On (1, 2), only (1, 1, 2) is valid for +, so it repeats across all 3 rows.
        small_mat = bound_add.generate_matrix_values(rng, (1, 2))
        assert small_mat == ((1, 1, 2), (1, 1, 2), (1, 1, 2))
        assert bound_add.consistent(("a", "b", "c")) is False
        assert bound_add.consistent((1, 1)) is False
        assert bound_add.consistent_matrix(((1, 1, 2), (1, 1, 2))) is False
        assert bound_add.consistent_matrix(((1, 1, 2), (1, 1, 2), (1, True)), COUNTS) is False
        assert bound_add.consistent_matrix(((1, 1, 2), (1, 1, 2), (1, 9)), COUNTS) is False
        assert bound_add.consistent_matrix(((1, 1, 2), (1, 1, 2), ("a", "b"))) is False
        assert bound_add.consistent_matrix(((1, 1, 2), (1, 1, 2), (1,)), COUNTS) is False


class TestExtensibilityAndProperties:
    def test_xor_pattern_rule_extends_binary_cell_rule_without_refactoring(self) -> None:
        class XorPatternRule(BinaryCellRule):
            @property
            def rule_type(self) -> RuleType:
                return RuleType.ARITHMETIC

            def applies_to(self, attribute: str | AttributeName | AttributeSpec) -> bool:
                from matrixgen.config import get_attribute_spec

                return get_attribute_spec(attribute).kind is AttributeKind.PATTERN

            def combine(
                self, first: AttributeValue, second: AttributeValue
            ) -> AttributeValue | None:
                if isinstance(first, frozenset) and isinstance(second, frozenset):
                    return first ^ second
                return None

        xor_rule = XorPatternRule()
        assert xor_rule.applies_to(PATTERN_SPEC) is True
        assert xor_rule.applies_to(AttributeName.SHAPE) is False

        rng = random.Random(42)
        grid = xor_rule.generate_matrix_values(rng, PATTERN_SPEC.domain)
        assert xor_rule.consistent_matrix(grid, PATTERN_SPEC.domain) is True
        assert (
            xor_rule.consistent(
                (frozenset({"h"}), frozenset({"v"}), frozenset({"h", "v"})),
                PATTERN_SPEC.domain,
            )
            is True
        )

    @given(seed=st.integers(min_value=0, max_value=100_000))
    def test_property_seed_determinism_and_self_consistency(self, seed: int) -> None:
        rules_and_domains: list[
            tuple[
                ConstantInRow | QuantitativeProgression | DistributionOfThree | ArithmeticRule,
                Sequence[AttributeValue],
            ]
        ] = [
            (ConstantInRow(), SHAPES),
            (QuantitativeProgression(), COUNTS),
            (QuantitativeProgression(), ORIENTATIONS),
            (QuantitativeProgression(step=2), EXTENDED_ORDINAL_5.domain),
            (DistributionOfThree(), SHAPES),
            (ArithmeticRule(), COUNTS),
            (ArithmeticRule(), SIZES),
        ]
        for rule, domain in rules_and_domains:
            out_a = rule.generate_matrix_values(random.Random(seed), domain)
            out_b = rule.generate_matrix_values(random.Random(seed), domain)
            assert out_a == out_b
            assert rule.consistent_matrix(out_a, domain) is True
            assert rule.consistent_matrix((out_a[0], out_a[1], out_a[2][:2]), domain) is True
            for row in out_a:
                assert rule.consistent(row, domain) is True
