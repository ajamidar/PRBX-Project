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
    in_domain,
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
    def test_attribute_domains(self) -> None:
        assert len(ATTRIBUTE_ORDER) == 5
        assert set(ATTRIBUTE_SPECS) == {a.value for a in ATTRIBUTE_ORDER}
        assert SHAPES == ("triangle", "square", "pentagon", "hexagon", "circle")
        assert ORIENTABLE_SHAPES == ("triangle", "square", "pentagon", "hexagon")
        assert SIZES == (1, 2, 3)
        assert SHADES == (0, 1, 2, 3)
        assert COUNTS == (1, 2, 3, 4)
        assert ORIENTATIONS == (0, 45, 90, 135)

    def test_shade_fills_are_greyscale(self) -> None:
        assert set(SHADE_GREYSCALE_FILLS) == set(SHADES)
        for hex_code in SHADE_GREYSCALE_FILLS.values():
            assert hex_code.startswith("#") and len(hex_code) == 7
            assert hex_code[1:3] == hex_code[3:5] == hex_code[5:7]

    def test_in_domain_rejects_bools(self) -> None:
        assert in_domain(1, SIZES) is True
        assert in_domain(0, SHADES) is True
        assert in_domain(True, SIZES) is False
        assert in_domain(False, SHADES) is False

    def test_get_attribute_spec(self) -> None:
        by_str = get_attribute_spec("shape")
        assert by_str == get_attribute_spec(AttributeName.SHAPE) == get_attribute_spec(by_str)

        with pytest.raises(KeyError):
            get_attribute_spec("unknown")

    def test_attribute_spec_validation(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            AttributeSpec(name="", kind=AttributeKind.CATEGORICAL, domain=("a", "b", "c"))
        with pytest.raises(ValueError, match="at least 3"):
            AttributeSpec(name="short", kind=AttributeKind.ORDINAL, domain=(1, 2))
        with pytest.raises(ValueError, match="duplicate"):
            AttributeSpec(name="dup", kind=AttributeKind.ORDINAL, domain=(1, 2, 2))
        with pytest.raises(ValueError, match="bool"):
            AttributeSpec(name="bools", kind=AttributeKind.ORDINAL, domain=(True, False, 2))
        with pytest.raises(ValueError, match="ORDINAL"):
            AttributeSpec(
                name="cat_arith",
                kind=AttributeKind.CATEGORICAL,
                domain=("a", "b", "c"),
                supports_arithmetic=True,
            )
        with pytest.raises(ValueError, match="integer"):
            AttributeSpec(
                name="str_arith",
                kind=AttributeKind.ORDINAL,
                domain=("s", "m", "l"),
                supports_arithmetic=True,
            )

    def test_weights_and_levels(self) -> None:
        assert (
            RULE_WEIGHTS[RuleType.CONSTANT_IN_ROW]
            < RULE_WEIGHTS[RuleType.QUANTITATIVE_PROGRESSION]
            < RULE_WEIGHTS[RuleType.DISTRIBUTION_OF_THREE]
            < RULE_WEIGHTS[RuleType.ARITHMETIC]
        )
        assert DIFFICULTY_MODEL_WEIGHTS.n_rules_coeff > 0
        assert set(LEVEL_SPECS) == set(DifficultyLevel)


class TestModel:
    def test_element_equality_and_lookup(self) -> None:
        e1 = Element(shape="triangle", size=2, shade=1, count=3, orientation=45)
        e2 = Element(shape="triangle", size=2, shade=1, count=3, orientation=45)
        assert e1 == e2
        assert len({e1, e2}) == 1
        assert e1.get_attribute("shape") == "triangle"
        assert e1.get_attribute("size") == 2
        assert e1.get_attribute("shade") == 1
        assert e1.get_attribute("count") == 3
        assert e1.get_attribute(AttributeName.ORIENTATION) == 45

        with pytest.raises(KeyError):
            e1.get_attribute("missing")

    def test_element_validation(self) -> None:
        with pytest.raises(ValueError):
            Element(shape="octagon", size=1, shade=0, count=1, orientation=0)
        with pytest.raises(ValueError):
            Element(shape="square", size=True, shade=0, count=1, orientation=0)
        with pytest.raises(ValueError):
            Element(shape="square", size=1, shade=0, count=1, orientation=30)

    def test_circle_orientation_locked_to_zero(self) -> None:
        circle = Element(shape="circle", size=2, shade=2, count=1, orientation=0)
        assert circle.orientation == DEFAULT_ORIENTATION

        with pytest.raises(ValueError, match="non-zero orientation"):
            Element(shape="circle", size=2, shade=2, count=1, orientation=90)

        tri = Element(shape="triangle", size=2, shade=2, count=1, orientation=90)
        updated = tri.with_attribute(AttributeName.SHAPE, "circle")
        assert updated.shape == "circle"
        assert updated.orientation == DEFAULT_ORIENTATION

    def test_element_updates_and_serialisation(self) -> None:
        elem = Element(shape="pentagon", size=1, shade=0, count=2, orientation=0)
        elem = (
            elem.with_attribute("shape", "hexagon")
            .with_attribute("size", 3)
            .with_attribute("shade", 2)
            .with_attribute("count", 4)
            .with_attribute("orientation", 135)
        )
        assert Cell.from_dict(elem.to_dict()).element == elem

        with pytest.raises(TypeError):
            elem.with_attribute("shape", 123)
        with pytest.raises(TypeError):
            elem.with_attribute("size", True)
        with pytest.raises(KeyError):
            elem.with_attribute("unknown", 1)
        with pytest.raises(KeyError):
            Element.from_dict({"shape": "square", "size": 1, "shade": 0})

    def _build_complete_matrix(self) -> Matrix:
        shapes = ("triangle", "square", "pentagon")
        cells = [
            [
                Cell(Element(shape=shapes[r], size=c + 1, shade=r, count=1, orientation=0))
                for c in range(3)
            ]
            for r in range(3)
        ]
        return Matrix.from_cells(cells)

    def test_matrix_masking_and_queries(self) -> None:
        complete = self._build_complete_matrix()
        assert complete.is_complete is True
        assert complete.require_cell(2, 2).get_attribute("size") == 3

        masked, answer = complete.mask_missing()
        assert masked.is_complete is False
        assert masked.cell_at(*MISSING_CELL_POS) is None
        assert answer.get_attribute("shape") == "pentagon"
        assert answer.get_attribute("size") == 3
        assert masked.visible_attribute_rows(AttributeName.SIZE) == ((1, 2, 3), (1, 2, 3), (1, 2))

        dicts = masked.to_grid_dicts()
        assert dicts[2][2] is None and dicts[0][0] is not None

        with pytest.raises(ValueError, match="masked"):
            masked.require_cell(2, 2)
        with pytest.raises(ValueError, match="already masked"):
            masked.mask_missing()
        with pytest.raises(IndexError):
            masked.cell_at(3, 0)

    def test_matrix_shape_checks(self) -> None:
        cell = Cell(Element(shape="circle", size=1, shade=0, count=1))
        with pytest.raises(ValueError, match="3 rows"):
            Matrix.from_cells([[cell, cell, cell]])
        with pytest.raises(ValueError, match="length"):
            Matrix.from_cells([[cell, cell], [cell, cell], [cell, cell]])
        with pytest.raises(ValueError, match="out of bounds"):
            Matrix.from_cells([[cell] * 3 for _ in range(3)], missing_pos=(3, 3))
        with pytest.raises(ValueError, match="Unexpected None"):
            Matrix.from_cells([[None, cell, cell], [cell, cell, cell], [cell, cell, None]])

    def test_item_validation(self) -> None:
        masked, answer = self._build_complete_matrix().mask_missing()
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
        option_cells = [*distractors[:correct_idx], answer, *distractors[correct_idx:]]
        options = tuple(
            Option(
                index=i,
                cell=c,
                is_correct=(i == correct_idx),
                distractor_type=None if i == correct_idx else "perturb_1",
                misconception=None if i == correct_idx else "wrong_size",
            )
            for i, c in enumerate(option_cells)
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
        verif = VerificationInfo(
            passed=True, n_matching_options=1, matching_indices=(3,), rejection_reason=None
        )

        item = Item(
            id="item_001",
            seed=42,
            level=DifficultyLevel.MEDIUM,
            predicted_difficulty=5.4,
            features=features,
            rules=(rule_info,),
            matrix=masked,
            solution=answer,
            options=options,
            correct_index=correct_idx,
            verification=verif,
        )
        assert item.options[item.correct_index].cell == answer
        assert rule_info.to_dict()["type"] == "quantitative_progression"
        assert features.to_dict()["n_rules"] == 2
        assert verif.to_dict()["passed"] is True

        failed_verif = VerificationInfo(passed=False, n_matching_options=2, rejection_reason="tie")
        assert failed_verif.to_dict()["rejection_reason"] == "tie"

        dup = list(options)
        dup[0] = Option(index=0, cell=distractors[1], is_correct=False, distractor_type="dup")
        with pytest.raises(ValueError, match="distinct"):
            Item(
                id="item_dup",
                seed=42,
                level=DifficultyLevel.MEDIUM,
                predicted_difficulty=5.4,
                features=features,
                rules=(rule_info,),
                matrix=masked,
                solution=answer,
                options=tuple(dup),
                correct_index=correct_idx,
            )

        with pytest.raises(ValueError, match="masked"):
            Item(
                id="item_complete",
                seed=42,
                level=DifficultyLevel.MEDIUM,
                predicted_difficulty=5.4,
                features=features,
                rules=(rule_info,),
                matrix=self._build_complete_matrix(),
                solution=answer,
                options=options,
                correct_index=correct_idx,
            )

        with pytest.raises(ValueError, match="distractor_type"):
            Option(index=0, cell=answer, is_correct=True, distractor_type="bad")
        with pytest.raises(ValueError, match="out of range"):
            Option(index=9, cell=answer, is_correct=False)
