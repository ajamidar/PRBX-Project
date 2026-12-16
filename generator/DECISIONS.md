# Design Decisions (`DECISIONS.md`)

Running log of design choices, trade-offs, and references for my MEng dissertation write-up.

## Phase 1: Config, Domain Model, and Rules

### D1.1 - Supporting Python 3.10 alongside 3.11+
- **Decision:** Set `requires-python = ">=3.10"` in `pyproject.toml` and stick to `from __future__ import annotations`, `(str, Enum)`, and `typing.TypeAlias` rather than 3.11-only stdlib helpers like `StrEnum`.
- **Rationale:** My local Windows dev setup currently runs Python 3.10.2, while CI/target machines may run 3.11+. Avoiding 3.11-only runtime imports means the exact same package installs and passes `mypy --strict` on both without version shims.
- **Source:** PEP 563, PEP 613.

### D1.2 - 1-based scales for `size` and `count` (and why arithmetic only applies there)
- **Decision:** Use `(1, 2, 3)` for `size` and `(1, 2, 3, 4)` for `count`, and only enable `ArithmeticRule` on those two attributes (`supports_arithmetic=True`).
- **Rationale:**
  1. Adding or subtracting counts (`1 + 2 = 3` shapes) or sizes (`small + medium = large`) makes visual sense; a count of `0` would leave an empty cell where `shape`, `shade`, and `orientation` disappear.
  2. Keeping `0` out of arithmetic domains means $a + b$ and $a - b$ can never give the same answer ($a + b = a - b \iff b = 0$), and `(0, 0, 0)` can never satisfy both `ConstantInRow` and `ArithmeticRule` at once.
  3. Within `{1, 2, 3, 4}`, `(1, 2, 3)` is the only `+` triple that also looks like a `+1` progression, and `(3, 2, 1)` is the only `-` triple that looks like a `-1` progression. Sampling 3 distinct valid triples across the 3 rows ensures at least two rows are non-progressions, avoiding single-attribute overlap between arithmetic and progression before the solver even runs.
- **Source:** Carpenter, Just & Shell (1990), Table 1 (*Figure addition or subtraction*); Matzen et al. (2010).

### D1.3 - Pure greyscale fills for `shade`
- **Decision:** Render the 4 `shade` levels `(0, 1, 2, 3)` as neutral greyscale fills (`#FFFFFF`, `#C2C2C2`, `#7A7A7A`, `#2B2B2B`) with `#000000` outlines, using no hue anywhere.
- **Rationale:** Roughly 8% of male participants have some form of colour-vision deficiency. Sticking strictly to luminance steps makes colour-blindness a non-issue, and keeping shade 3 at `#2B2B2B` rather than `#000000` stops dark fills from swallowing black outlines.
- **Source:** WCAG 2.1 Success Criterion 1.4.1 (*Use of Color*).

### D1.4 - Locking `circle` to `0` degrees
- **Decision:** Reject `Element(shape="circle", orientation!=0)` on construction, and automatically reset `orientation` to `0` when `Element.with_attribute()` changes a shape to `"circle"`.
- **Rationale:** A rotated circle looks identical in SVG at `0`, `45`, `90`, and `135` degrees. Allowing hidden non-zero angles on circles would let the data model diverge from what participants actually see on screen - leading to unsolvable orientation rules or "different" distractors that render as identical circles.
- **Source:** Matzen et al. (2010) on perceptually indistinguishable distractors.

### D1.5 - Non-wrapping progressions and shared step direction
- **Decision:** Keep `QuantitativeProgression` within domain bounds (`0 <= start + 2*step < len(domain)`) with no wrap-around, and share one signed step across all 3 rows of a matrix.
- **Rationale:** If a 3-level attribute like `size` wrapped around (`2 -> 3 -> 1`), every wrapped progression would just be a cyclic shift - colliding directly with `DistributionOfThree`. Without wrapping, `+/-1` works on any domain of size >= 3, while `+/-2` naturally unlocks whenever a domain has >= 5 levels. Keeping one step direction across all 3 rows matches how pairwise progression works in Raven items.
- **Source:** Carpenter, Just & Shell (1990), *Quantitative pairwise progression*.

### D1.6 - Cyclic shifts vs 3x3 Latin squares in `DistributionOfThree`
- **Decision:** Build `DistributionOfThree` grids by picking an ordered triple `(a, b, c)` of 3 distinct values and shuffling its 3 cyclic shifts `(a, b, c)`, `(b, c, a)`, `(c, a, b)` across the 3 rows.
- **Rationale:** For 3 distinct symbols, the only rows that don't clash with `(a, b, c)` in any column (its derangements) are its two cyclic shifts. Across all $3! = 6$ starting triples and $2$ orderings of the remaining two shifts, that gives all $12$ Latin squares of order 3 - so row-wise cyclic shifts and row/column Latin squares are the exact same set of grids.
- **Source:** Carpenter, Just & Shell (1990), *Distribution of three values*.

### D1.7 - Frozen dataclasses, masked target cell, and `bool`/`int` guard
- **Decision:** Make all model classes `@dataclass(frozen=True)`, store `(2, 2)` as `None` on masked `Matrix` instances, and check `type(value) is type(candidate)` during domain validation.
- **Rationale:**
  - Setting `(2, 2)` to `None` means the problem `Matrix` handed to `solver.py` in Phase 3 physically doesn't contain the answer.
  - Frozen models can go straight into sets to check that all 8 options are distinct.
  - Exact type checks stop Python's `isinstance(True, int)` (`True == 1`) quirk from letting booleans sneak into integer domains.

### D1.8 - Keeping pattern/XOR rules easy to add (`BinaryCellRule` & `Element.extras`)
- **Decision:** Add `BinaryCellRule(Rule)` as the parent of `ArithmeticRule`, support `frozenset[str]` in `AttributeValue` (`AttributeKind.PATTERN`), and store future extra attributes in `Element.extras`.
- **Rationale:** Overlay rules like `XOR`, `AND`, and `OR` follow the same `cell3 = combine(cell1, cell2)` structure as row arithmetic. Factoring that loop into `BinaryCellRule` now means adding an `XOR` rule later takes ~15 lines (just `applies_to` and `combine`) without touching existing models or serialisers.
- **Source:** Carpenter, Just & Shell (1990).

### D1.9 - Initial difficulty weights in `config.py`
- **Decision:** Keep all rule weights (`1.0`, `1.8`, `2.5`, `3.0`) and difficulty coefficients in `config.py`, ranked according to Carpenter et al.'s working-memory hierarchy.
- **Rationale:** The ordering comes from cognitive theory (identity < progression < distribution of three < figure +/-), while the exact numbers are initial priors to correlate against pilot participant accuracy (Spearman) and IRT difficulty estimates later.
- **Source:** Carpenter, Just & Shell (1990); Embretson (1998).
