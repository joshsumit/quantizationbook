# Appendix C: Floating-Point Representation

This chapter defines floating-point representation as the numerical reference for quantization.

## Quantization Context

It explains how Float32 encodes values in hardware and how its numerical properties relate to lower-precision formats.

---

## Fixed-Point and Floating-Point Representation

An 8-digit fixed-point representation keeps the radix point at the midpoint, separating whole and fractional portions.

```text
[d][d][d][d].[d][d][d][d]
```

This format represents values such as `0012.5000`. Its fixed range overflows at large magnitudes and gives coarse precision at very small values. Floating-point representation uses a sign, a precision field, and an exponent that scales the precision field. Scientific notation illustrates this structure:

\\[
2.99792458 \times 10^8,
\quad
5.3 \times 10^{-11}
\\]

Digital hardware uses base 2. The sign selects polarity, the exponent selects scale, and the fraction records local detail.

---

## IEEE 754 Float32 Bit Layout

Float32 combines wide dynamic range with local precision. Its 32-bit word contains three fields: `Sign`, `Exponent`, and `Fraction`.

The bit layout is:

```text
31 30          23 22                                 0
+---+-------------+------------------------------------+
| S |  Exponent   |              Fraction              |
+---+-------------+------------------------------------+
 1 bit   8 bits                 23 bits
```

The sign field `S` controls polarity (`0` positive, `1` negative). The exponent field `E` selects the power-of-two scale window, and the fraction field stores local detail within that window.


Normalization assigns ordinary nonzero values a canonical binary form. A normalized value has exactly one nonzero digit, always `1`, to the left of the binary point. For example, `1.01 \\times 2^3` is normalized, and `0.101 \\times 2^4` normalizes to `1.01 \\times 2^3`.

IEEE-754 omits the leading `1` from storage because every normalized binary significand contains it. This **implicit leading 1** gives normalized Float32 values 24 bits of precision: one implicit bit plus 23 stored fraction bits. The value equation is:

The term $(-1)^S$ in this equation selects the sign:

1. If `S = 0`, then \\((-1)^S = +1\\).
2. If `S = 1`, then \\((-1)^S = -1\\).

This factor applies the selected sign to the final value.

\\[
\text{Value} = (-1)^S \times \text{Significand} \times 2^{(E - 127)}
\\]

Here, `Significand` is the precision value after restoring the implicit leading `1`.

Float32 stores the exponent with a bias (fixed offset added to the true exponent) of `127`. This bias lets an unsigned 8-bit field represent positive and negative real exponents while preserving numerical ordering and simplifying hardware comparison.

The stored exponent represents the true exponent as follows:

1. Stored exponent `E = 127` means real exponent `0`.
2. Stored exponent `E = 128` means real exponent `+1`.
3. Stored exponent `E = 126` means real exponent `-1`.

The stored field represents a shifted exponent scale centered at `127`.

\[
\text{Significand} = 1 + \text{Fraction}
\]

`Fraction` refers to the stored bit field, and `Significand` refers to the effective precision value used in computation. `Mantissa` is a legacy informal term; this chapter uses `Fraction` and `Significand` to distinguish the stored field from the reconstructed value.

Normalized Float32 provides 24 effective bits of precision: one implicit bit plus 23 stored fraction bits.

### Edge Case: Subnormal Numbers

When the exponent field is all zeros (`E = 0`), the representation enters the **subnormal** regime for very small values near zero.

Subnormal values omit the implicit leading `1`:

\[
\text{Value}_{\text{subnormal}} = (-1)^S \times (0 + \text{Fraction}) \times 2^{-126}
\]

Subnormal values approach zero in smaller increments and provide lower precision than normalized values. Some accelerators flush subnormals to zero for speed, which affects tiny gradients.

---

## Float32 Encoding Example: 2.5

First, convert the decimal value to binary.

\[
2.5_{10} = 10.1_2
\]

Next, normalize the binary value.

\[
10.1_2 = 1.01_2 \times 2^1
\]

Build the fields from the normalized form. The value is positive, so the sign bit is `0`. The true exponent is `1`, so the stored exponent is `1 + 127 = 128 = 10000000_2`. The fraction field contains the bits after `1.`, padded to 23 bits:

```text
01000000000000000000000
```

Finally, pack the three fields.

```text
0 | 10000000 | 01000000000000000000000
```

The complete 32-bit representation is:

```text
01000000001000000000000000000000
```

Its hexadecimal representation is:

```text
0x40200000
```

The Float32 bit pattern for `2.5` is `0x40200000`.

---

## Nonuniform Float32 Precision

For a fixed true exponent $e$, normalized values occupy the window:

\[
[2^e,\;2^{e+1})
\]

The 23-bit fraction field gives $2^{23}$ adjacent intervals within each window.

The spacing is ULP (Unit in the Last Place), the distance between adjacent representable values in that local range:

\[
\Delta_e = 2^{e-23}
\]

Spacing doubles whenever $e$ increases by 1.

Examples:

1. In $[1,2)$, $e=0$, so spacing is $2^{-23} \approx 1.19 \times 10^{-7}$.
2. In $[1024,2048)$, $e=10$, so spacing is $2^{-13} = 1/8192 \approx 1.22 \times 10^{-4}$.

Each window contains the same number of fraction intervals, and larger windows have wider gaps between adjacent values.

Small magnitudes receive finer absolute resolution, and large magnitudes occupy a broader range. In machine learning, this preserves detail in small gradients and supports large activations.

### Floating-Point and Fixed-Point Grids

Float32 behaves as a sliding precision window. INT8 behaves as a fixed uniform grid.

```text
Float32 (sliding window):

Near 1.0                  Near 1024
|.|.|.|.|.|.|.|.|         |....|....|....|....|
tiny gaps                 wider gaps

INT8 (fixed grid over chosen range):

|---|---|---|---|---|---|---|---|
same gap everywhere inside that range
```

Float32 adapts spacing to magnitude, giving smaller values finer local detail and larger values wider gaps. INT8 uses one constant step across the selected range and gives hardware a uniform integer representation.

---

## INT8 Representation

INT8 provides 256 discrete codes. Quantization maps a continuous floating-point range to these integer codes. The codes cover the selected real range `[r_min, r_max]` with a uniform step, where `r_min` and `r_max` are the smallest and largest selected values:

\[
\Delta = \frac{r_{\max} - r_{\min}}{255}
\]

For the range `[-1.0, 1.0]`:

\[
\Delta = \frac{1.0 - (-1.0)}{255} = \frac{2}{255} \approx 0.007843
\]

Values separated by less than approximately `0.007843` can map to the same quantized code. For example, `0.50000` and `0.50400` can map to the same INT8 level, so the distinction disappears. This contributes to quantization error, the difference between an original real value and its reconstructed quantized value.

---

## Float16 and BFloat16 Formats

Reduced-precision floating-point formats use fewer bits for the same basic fields. Exponent bits govern dynamic range, and fraction bits govern detail between adjacent values at a given scale.

| Format | Exponent Bits | Fraction Bits | Dynamic Range | Local Precision |
| :-- | :--: | :--: | :-- | :-- |
| Float32 | 8 | 23 | Very wide | High |
| Float16 | 5 | 10 | Narrower | Medium |
| BFloat16 | 8 | 7 | Wide (close to Float32) | Lower |

Exponent bits govern dynamic range, and fraction bits govern local precision.

---

## Quantization Implications

Float32 balances dynamic range and local precision through its exponent and fraction fields. INT8 replaces that adaptive grid with a smaller uniform grid whose scale and zero-point define the mapping. The finite code set reduces storage, memory traffic, and arithmetic cost, while introducing approximation that deployment measurements must quantify.

The next chapter formalizes the scale-and-zero-point mapping and tracks quantization error through model pipelines.




