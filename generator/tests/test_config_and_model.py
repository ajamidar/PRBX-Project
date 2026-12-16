"""Tests for config domains/weights and core model dataclasses."""

from __future__ import annotations

import pytest

from matrixgen.config import (
    ATTRIBUTE_ORDER,
    ATTRIBUTE_SPECS,
    COUNTS,
    DEFAULT_ORIENTATION,
    DIFFICULTY_MODEL_WEIGHTS,
    LEVEL_SPECS,
    MISSING_CELL_POS,
    NUM_OPTIONS,
    ORIENTABLE_SHAPES,
    ORIENTATIONS,
    RULE_WEIGHTS,
    SHADE_GREYSCALE_FILLS,
    SHADES,
    SHAPES,
    SIZES,
    AttributeKind,
    AttributeName,
    AttributeSpec,
    DifficultyLevel,
    RuleType,
    get_attribute_spec,
    is_exact_domain_member,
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


class TestConfig:
    def test_v1_attribute_domains_and_order(self) -> None:
        assert len(ATTRIBUTE_ORDER) == 5
        assert set(ATTRIBUTE_SPECS.keys()) == {a.value for a in ATTRIBUTE_ORDER}
        assert SHAPES == ("triangle", "square", "pentagon", "hexagon", "circle")
        assert ORIENTABLE_SHAPES == ("triangle", "square", "pentagon", "hexagon")
        assert SIZES == (1, 2, 3)
        assert SHADES == (0, 1, 2, 3)
        assert COUNTS == (1, 2, 3, 4)
        assert ORIENTATIONS == (0, 45, 90, 135)

    def test_greyscale_shades_are_achromatic(self) -> None:
        assert set(SHADE_GREYSCALE_FILLS.keys()) == set(SHADES)
        for hex_color in SHADE_GREYSCALE_FILLS.values():
            assert hex_color.startswith("#") and len(hex_color) == 7
            # R == G == B guarantees pure greyscale with no hue cue.
            r, g, b = hex_color[1:3], hex_color[3:5], hex_color[5:7]
            assert r == g == b

    def test_exact_domain_member_rejects_booleans(self) -> None:
        assert is_exact_domain_member(1, SIZES) is True
        assert is_exact_domain_member(0, SHADES) is True
        assert is_exact_domain_member(True, SIZES) is False
        assert is_exact_domain_member(False, SHADES) is False

    def test_get_attribute_spec_resolution(self) -> None:
        spec_by_str = get_attribute_spec("shape")
        spec_by_enum = get_attribute_spec(AttributeName.SHAPE)
        spec_by_obj = get_attribute_spec(spec_by_str)
        assert spec_by_str == spec_by_enum == spec_by_obj

        with pytest.raises(KeyError, match="Unknown attribute"):
            get_attribute_spec("nonexistent")

    def test_attribute_spec_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            AttributeSpec(name="", kind=AttributeKind.CATEGORICAL, domain=("a", "b", "c"))

        with pytest.raises(ValueError, match="at least 3"):
            AttributeSpec(name="too_small", kind=AttributeKind.ORDINAL, domain=(1, 2))

        with pytest.raises(ValueError, match="duplicate"):
            AttributeSpec(name="dups", kind=AttributeKind.ORDINAL, domain=(1, 2, 2))

        with pytest.raises(ValueError, match="bool"):
            AttributeSpec(name="bools", kind=AttributeKind.ORDINAL, domain=(True, False, 2))

        with pytest.raises(ValueError, match="must have kind ORDINAL"):
            AttributeSpec(
                name="bad_arith_kind",
                kind=AttributeKind.CATEGORICAL,
                domain=("a", "b", "c"),
                supports_arithmetic=True,
            )

        with pytest.raises(ValueError, match="must contain only integers"):
            AttributeSpec(
                name="bad_arith_type",
                kind=AttributeKind.ORDINAL,
                domain=("s", "m", "l"),
                supports_arithmetic=True,
            )

    def test_rule_weights_and_levels_follow_theory_ordering(self) -> None:
        assert (
            RULE_WEIGHTS[RuleType.CONSTANT_IN_ROW]
            < RULE_WEIGHTS[RuleType.QUANTITATIVE_PROGRESSION]
            < RULE_WEIGHTS[RuleType.DISTRIBUTION_OF_THREE]
            < RULE_WEIGHTS[RuleType.ARITHMETIC]
        )
        assert DIFFICULTY_MODEL_WEIGHTS.n_rules_coeff > 0
        assert set(LEVEL_SPECS.keys()) == {
            DifficultyLevel.PRACTICE,
            DifficultyLevel.EASY,
            DifficultyLevel.MEDIUM,
            DifficultyLevel.HARD,
            DifficultyLevel.VERY_HARD,
        }


class TestModel:
    def test_element_creation_and_hashability(self) -> None:
        e1 = Element(shape="triangle", size=2, shade=1, count=3, orientation=45)
        e2 = Element(shape="triangle", size=2, shade=1, count=3, orientation=45)
        assert e1 == e2
        assert len({e1, e2}) == 1
        assert e1.get_attribute("shape") == "triangle"
        assert e1.get_attribute(AttributeName.ORIENTATION) == 45

    def test_element_rejects_invalid_domains_and_booleans(self) -> None:
        with pytest.raises(ValueError, match="Invalid value"):
            Element(shape="octagon", size=1, shade=0, count=1, orientation=0)

        with pytest.raises(ValueError, match="Invalid value"):
            Element(shape="square", size=True, shade=0, count=1, orientation=0)

        with pytest.raises(ValueError, match="Invalid value"):
            Element(shape="square", size=1, shade=0, count=1, orientation=30)

    def test_circle_rotational_invariance_enforced(self) -> None:
        valid_circle = Element(shape="circle", size=2, shade=2, count=1, orientation=0)
        assert valid_circle.orientation == DEFAULT_ORIENTATION

        with pytest.raises(ValueError, match="rotationally invariant"):
            Element(shape="circle", size=2, shade=2, count=1, orientation=90)

        rotated_tri = Element(shape="triangle", size=2, shade=2, count=1, orientation=90)
        morphed = rotated_tri.with_attribute(AttributeName.SHAPE, "circle")
        assert morphed.shape == "circle"
        assert morphed.orientation == DEFAULT_ORIENTATION

    def test_element_extras_and_json_roundtrip(self) -> None:
        elem = Element(
            shape="pentagon",
            size=3,
            shade=0,
            count=4,
            orientation=135,
            extras=(
                ("overlay", frozenset({"diag_ne", "horiz"})),
                ("border", "dashed"),
            ),
        )
        # Extras get normalised into key order ("border" before "overlay").
        assert elem.extras[0][0] == "border"
        assert elem.get_attribute("overlay") == frozenset({"diag_ne", "horiz"})

        with pytest.raises(KeyError):
            elem.get_attribute("missing_attr")

        serialized = elem.to_dict()
        assert serialized["overlay"] == ["diag_ne", "horiz"]
        restored = Element.from_dict(serialized)
        assert restored == elem

    def test_element_extras_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="Core attribute"):
            Element(
                shape="square",
                size=1,
                shade=0,
                count=1,
                extras=(("shape", "square"),),
            )
        with pytest.raises(ValueError, match="Duplicate extra"):
            Element(
                shape="square",
                size=1,
                shade=0,
                count=1,
                extras=(("tag", "a"), ("tag", "b")),
            )
        with pytest.raises(ValueError, match="bool"):
            Element(
                shape="square",
                size=1,
                shade=0,
                count=1,
                extras=(("flag", True),),
            )

    def test_element_from_mapping_type_errors(self) -> None:
        with pytest.raises(KeyError, match="Missing required"):
            Element.from_mapping({"shape": "square", "size": 1, "shade": 0})
        with pytest.raises(TypeError, match="shape must be str"):
            Element.from_mapping({"shape": 1, "size": 1, "shade": 0, "count": 1})
        with pytest.raises(TypeError, match="size must be int"):
            Element.from_mapping({"shape": "square", "size": True, "shade": 0, "count": 1})
        with pytest.raises(ValueError, match="Boolean attribute"):
            Element.from_dict({"shape": "square", "size": 1, "shade": 0, "count": 1, "flag": False})
        with pytest.raises(ValueError, match="Unsupported attribute"):
            Element.from_dict({"shape": "square", "size": 1, "shade": 0, "count": 1, "bad": 1.5})

    def test_cell_overlays_and_roundtrip(self) -> None:
        base = Element(shape="square", size=3, shade=0, count=1, orientation=0)
        overlay = Element(shape="circle", size=1, shade=3, count=1, orientation=0)
        cell = Cell(element=base, overlays=(overlay,))
        assert cell.get_attribute("shape") == "square"
        payload = cell.to_dict()
        assert "overlays" in payload
        assert Cell.from_dict(payload) == cell

    def _sample_complete_matrix(self) -> Matrix:
        shapes = ("triangle", "square", "pentagon")
        cells = [
            [
                Cell(Element(shape=shapes[r], size=c + 1, shade=r, count=1, orientation=0))
                for c in range(3)
            ]
            for r in range(3)
        ]
        return Matrix.from_cells(cells)

    def test_matrix_masking_and_accessors(self) -> None:
        complete = self._sample_complete_matrix()
        assert complete.is_complete is True
        assert complete.require_cell(2, 2).get_attribute("size") == 3

        masked, solution = complete.mask_missing()
        assert masked.is_complete is False
        assert masked.cell_at(*MISSING_CELL_POS) is None
        assert solution.get_attribute("shape") == "pentagon"
        assert solution.get_attribute("size") == 3

        vis_sizes = masked.visible_attribute_rows(AttributeName.SIZE)
        assert vis_sizes == ((1, 2, 3), (1, 2, 3), (1, 2))
        grid_dicts = masked.to_grid_dicts()
        assert grid_dicts[2][2] is None
        assert grid_dicts[0][0] is not None

        with pytest.raises(ValueError, match="masked"):
            masked.require_cell(2, 2)
        with pytest.raises(ValueError, match="already masked"):
            masked.mask_missing()
        with pytest.raises(IndexError):
            masked.cell_at(3, 0)

    def test_matrix_rejects_malformed_grids(self) -> None:
        cell = Cell(Element(shape="circle", size=1, shade=0, count=1))
        with pytest.raises(ValueError, match="3 rows"):
            Matrix.from_cells([[cell, cell, cell]])
        with pytest.raises(ValueError, match="3 columns"):
            Matrix.from_cells([[cell, cell], [cell, cell], [cell, cell]])
        with pytest.raises(ValueError, match="Invalid missing_pos"):
            Matrix.from_cells([[cell] * 3 for _ in range(3)], missing_pos=(3, 3))
        with pytest.raises(ValueError, match="Unexpected missing cell"):
            Matrix.from_cells([[None, cell, cell], [cell, cell, cell], [cell, cell, None]])

    def test_item_and_option_invariants(self) -> None:
        masked, solution = self._sample_complete_matrix().mask_missing()
        distractors = [
            Cell(Element(shape="triangle", size=1, shade=0, count=1, orientation=0)),
            Cell(Element(shape="triangle", size=2, shade=1, count=2, orientation=45)),
            Cell(Element(shape="square", size=1, shade=2, count=3, orientation=90)),
            Cell(Element(shape="square", size=3, shade=3, count=4, orientation=135)),
            Cell(Element(shape="hexagon", size=2, shade=0, count=1, orientation=0)),
            Cell(Element(shape="hexagon", size=3, shade=1, count=2, orientation=45)),
            Cell(Element(shape="circle", size=1, shade=2, count=3, orientation=0)),
        ]
        correct_idx = 3
        all_cells = [*distractors[:correct_idx], solution, *distractors[correct_idx:]]
        options = tuple(
            Option(
                index=idx,
                cell=c,
                is_correct=(idx == correct_idx),
                distractor_type=None if idx == correct_idx else "perturb_1",
                misconception=None if idx == correct_idx else "wrong_size",
            )
            for idx, c in enumerate(all_cells)
        )
        assert len(options) == NUM_OPTIONS
        assert options[0].to_dict()["misconception"] == "wrong_size"

        rule_info = AppliedRuleInfo(
            attribute="size",
            rule_type=RuleType.QUANTITATIVE_PROGRESSION,
            params={"step": 1},
            weight=RULE_WEIGHTS[RuleType.QUANTITATIVE_PROGRESSION],
        )
        features = DifficultyFeatures(
            n_rules=2,
            rule_types=("constant_in_row", "quantitative_progression"),
            attributes_varied=("shape", "size"),
            distractor_similarity=0.75,
        )
        verif = VerificationInfo(passed=True, n_matching_options=1, matching_indices=(3,))

        item = Item(
            id="item_001",
            seed=42,
            level=DifficultyLevel.MEDIUM,
            predicted_difficulty=5.4,
            features=features,
            rules=(rule_info,),
            matrix=masked,
            solution=solution,
            options=options,
            correct_index=correct_idx,
            verification=verif,
        )
        assert item.options[item.correct_index].cell == solution
        assert rule_info.to_dict()["type"] == "quantitative_progression"
        assert features.to_dict()["n_rules"] == 2
        assert verif.to_dict()["passed"] is True

        # Duplicate answer options aren't allowed.
        dup_options = list(options)
        dup_options[0] = Option(
            index=0, cell=distractors[1], is_correct=False, distractor_type="dup"
        )
        with pytest.raises(ValueError, match="distinct"):
            Item(
                id="item_dup",
                seed=42,
                level=DifficultyLevel.MEDIUM,
                predicted_difficulty=5.4,
                features=features,
                rules=(rule_info,),
                matrix=masked,
                solution=solution,
                options=tuple(dup_options),
                correct_index=correct_idx,
            )

        # Item matrix has to have cell (2, 2) masked out.
        with pytest.raises(ValueError, match="masked"):
            Item(
                id="item_unmasked",
                seed=42,
                level=DifficultyLevel.MEDIUM,
                predicted_difficulty=5.4,
                features=features,
                rules=(rule_info,),
                matrix=self._sample_complete_matrix(),
                solution=solution,
                options=options,
                correct_index=correct_idx,
            )

        # The right answer shouldn't carry a distractor label.
        with pytest.raises(ValueError, match="distractor_type=None"):
            Option(index=0, cell=solution, is_correct=True, distractor_type="bad")
