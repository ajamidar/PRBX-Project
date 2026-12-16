# Design Decisions

Notes on non-obvious design choices and psychometric trade-offs for the dissertation write-up.

## 1-based scales for `size` and `count`

`size` uses `(1, 2, 3)` and `count` uses `(1, 2, 3, 4)`, and `ArithmeticRule` is restricted to those two attributes (`supports_arithmetic=True`).

First, adding counts (`1 + 2 = 3` shapes) or relative sizes (`small + medium = large`) maps directly onto physical magnitude, whereas a count of `0` would leave a blank cell where `shape`, `shade`, and `orientation` disappear. Second, keeping `0` out of arithmetic domains means $a + b$ and $a - b$ never give the same result ($a + b = a - b \iff b = 0$), and `(0, 0, 0)` can never satisfy both `ConstantInRow` and `ArithmeticRule` at once.

Finally, in `{1, 2, 3, 4}`, `(1, 2, 3)` is the only addition triple that also forms a `+1` progression, and `(3, 2, 1)` is the only subtraction triple that forms a `-1` progression. Sampling 3 distinct triples across the 3 rows guarantees at least two rows are non-progressions, so generated arithmetic grids do not accidentally collapse into simple progressions (Carpenter, Just & Shell, 1990; Matzen et al., 2010).

## Greyscale fills for accessibility

`shade` has 4 ordinal levels `(0, 1, 2, 3)` rendered strictly as neutral greys (`#FFFFFF`, `#C2C2C2`, `#7A7A7A`, `#2B2B2B`) with `#000000` strokes. Avoiding colour hues altogether keeps contrast identical for participants with colour-vision deficiency (WCAG 2.1 SC 1.4.1), and stopping level 3 at `#2B2B2B` keeps figure outlines distinguishable against dark fills.

## Locking `circle` to `0` degrees

`Element` rejects `shape="circle"` with any non-zero `orientation`, and `Element.with_attribute("shape", "circle")` resets `orientation` to `0`. Because a circle looks identical at `0`, `45`, `90`, and `135` degrees, allowing hidden orientation values on circles would let internal metadata diverge from the rendered SVG and risk producing visually identical distractors (Matzen et al., 2010).

## Non-wrapping ordinal progressions

`QuantitativeProgression` indexes into an attribute's ordered domain without wrapping around at the boundaries (`0 <= start + 2*step < len(domain)`), and holds one signed step across all 3 rows. Allowing wrap-around on a 3-value domain like `size` (`2 -> 3 -> 1`) would turn every wrapped progression into a cyclic shift and collide with `DistributionOfThree`. Under bounded indexing, `+/-1` fits any domain of length `>= 3`, while `+/-2` becomes available on domains of length `>= 5` (Carpenter, Just & Shell, 1990).

## Cyclic shifts and 3x3 Latin squares

`DistributionOfThree` picks an ordered triple `(a, b, c)` of 3 distinct domain values and shuffles its 3 cyclic shifts `(a, b, c)`, `(b, c, a)`, `(c, a, b)` across the 3 rows. On 3 symbols, the two non-identity cyclic shifts are the only derangements of row 0. Across all `3! = 6` starting triples and `2` orderings of the remaining two shifts, this produces all `12` order-3 Latin squares on `{a, b, c}`, so row-wise cyclic distribution and column-wise Latin-square distribution always agree.

## Immutability, masked target cell, and `bool` checks

All domain models (`Element`, `Cell`, `Matrix`, `Option`, `Item`) are frozen dataclasses. Masking cell `(2, 2)` sets `rows[2][2]` to `None` on the problem `Matrix` and returns the removed `Cell` separately, so the independent solver only ever receives the 8 visible cells and the 8 candidate options. Domain membership checks also verify `type(value) is type(item)` because `bool` subclasses `int` in Python (`True == 1`).

## Extending to pattern/overlay rules (`BinaryCellRule`)

`ArithmeticRule` inherits from `BinaryCellRule`, which implements row/matrix generation and validation for any deterministic law of the form `cell3 = combine(cell1, cell2)`. Adding set-based overlay rules such as `XOR` or `AND` over `AttributeKind.PATTERN` (`frozenset[str]`) only requires subclassing `BinaryCellRule` with `applies_to()` and `combine()`.

## Initial difficulty weights

Rule weights (`1.0`, `1.8`, `2.5`, `3.0`) and feature coefficients in `config.py` follow the cognitive processing hierarchy in Carpenter, Just & Shell (1990) and Embretson's (1998) cognitive design system approach. Exact magnitudes are initial estimates to be calibrated against observed pilot accuracy and IRT difficulty parameters.
