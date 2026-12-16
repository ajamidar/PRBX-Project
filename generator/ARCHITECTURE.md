# Architecture Notes

Overview of the modules currently implemented in `generator/src/matrixgen/`.

## Layout

```text
generator/
  pyproject.toml
  README.md
  DECISIONS.md
  src/matrixgen/
    __init__.py
    config.py
    model.py
    rules.py
  tests/
    test_config_and_model.py
    test_rules.py
```

## `config.py`

Holds all grid dimensions, attribute domains, rule weights, and level definitions in one place so other modules do not hard-code numbers or domain lists.

Attributes are defined via `AttributeSpec(name, kind, domain, supports_arithmetic)`:

| Attribute | Kind | Domain | Arithmetic |
| :--- | :--- | :--- | :--- |
| `shape` | categorical | `triangle`, `square`, `pentagon`, `hexagon`, `circle` | no |
| `size` | ordinal | `1, 2, 3` | yes |
| `shade` | ordinal | `0, 1, 2, 3` (greyscale `#FFFFFF` to `#2B2B2B`) | no |
| `count` | ordinal | `1, 2, 3, 4` | yes |
| `orientation` | ordinal | `0, 45, 90, 135` (locked to `0` for `circle`) | no |

`in_domain()` checks exact type alongside equality so Python booleans (`True == 1`) cannot pass as integer levels. `RULE_WEIGHTS`, `DIFFICULTY_MODEL_WEIGHTS`, and `LEVEL_SPECS` define the initial difficulty model parameters (Carpenter, Just & Shell, 1990; Embretson, 1998; Matzen et al., 2010).

## `model.py`

Frozen dataclasses representing figures and problem items:

- `Element`: stores `shape`, `size`, `shade`, `count`, and `orientation`, validates values against `ATTRIBUTE_SPECS`, enforces `orientation == 0` on circles, and provides `get_attribute()`, `with_attribute()`, `to_dict()`, and `from_dict()`.
- `Cell`: wraps an `Element` for placement in a grid or option list.
- `Matrix`: holds a `3x3` tuple of `Cell | None`. Calling `mask_missing()` replaces `(2, 2)` with `None` and returns `(masked_matrix, answer_cell)` so the masked grid handed to the solver never carries the answer. `visible_attribute_rows()` extracts row values while skipping `None`.
- `Option`, `AppliedRuleInfo`, `DifficultyFeatures`, `VerificationInfo`, `Item`: represent a full 8-option item and check structural invariants on construction (masked matrix, 8 distinct option cells indexed `0..7`, and a single correct option at `correct_index` matching `solution`).

## `rules.py`

Row-wise rule hierarchy built on the abstract `Rule` base class. Each rule supports single-row checks (`applies_to`, `generate_row_values`, `consistent`) and 3-row matrix checks (`generate_matrix_values`, `consistent_matrix`, where row 2 can have 2 visible cells when `(2, 2)` is masked). All randomness comes from an explicit `random.Random` instance.

- `ConstantInRow`: repeats one value across a row (`(v, v, v)`) and samples 3 distinct values across the 3 rows so active row-constant rules remain distinct from unvaried background attributes.
- `QuantitativeProgression`: steps by `-2, -1, +1, +2` along ordinal domain indices without wrap-around, keeping one shared step direction across all 3 rows. Steps of `+/-2` only apply when `len(domain) >= 5`.
- `DistributionOfThree`: picks 3 distinct values `(a, b, c)` and shuffles the 3 cyclic shifts `(a, b, c)`, `(b, c, a)`, `(c, a, b)` across the 3 rows, forming a `3x3` Latin square.
- `BinaryCellRule` and `ArithmeticRule`: `BinaryCellRule` handles rules of the form `cell3 = combine(cell1, cell2)` so pattern rules like `XOR` or `AND` can be added by implementing `combine()`. `ArithmeticRule` implements `+` and `-` on `size` and `count`, keeping one operator across all 3 rows and sampling 3 distinct valid triples so arithmetic grids do not overlap with simple progressions.
