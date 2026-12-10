# Chapter 2: Number Representation: Floating Point and Integers

Chapter 1 showed that inference speed and energy depend on how many bits each value occupies. Before quantization can reduce those bits, it helps to know exactly what the bits encode in the formats involved. A quantized model converts between two families of number formats: floating-point formats such as FP32, FP16 and BF16, in which models are trained and in which the original values live, and integer formats such as INT8 and INT4, in which quantized values are stored and multiplied. The two families make opposite choices about how to spend their bits, and those choices explain both why quantization works and where it fails.

Chapter 1 showed why inference benefits from narrower representations. This
chapter explains how floating-point and integer formats encode values and
where their range and precision limits lie. Its worked examples let you
decode a binary float, predict FP16 overflow and state an integer type's
range.

## Fixed Point and Floating Point

A **fixed-point** number is an integer with an implicit scale. If a 16-bit integer \\(k\\) is interpreted as \\(k \cdot 2^{-8}\\), the format has 8 integer bits and 8 fractional bits, and every representable value is a multiple of \\(2^{-8} = 0.00390625\\). Hardware adds and multiplies such numbers with ordinary integer instructions, then shifts the result to restore the scale. The spacing between neighboring values is the same everywhere, so precision is uniform in absolute terms. The cost is range: the largest value is fixed by the number of integer bits, and small values close to zero are represented with very few significant digits.

A **floating-point** number spends some of its bits on an exponent that moves the binary point. Scientific notation is the decimal version of the idea: \\(2.99792458 \times 10^{8}\\) and \\(5.3 \times 10^{-11}\\) both carry a handful of significant digits, and the exponent places them anywhere across twenty orders of magnitude. A floating-point format therefore keeps roughly the same *relative* precision at every magnitude, and its absolute spacing grows with the value. That property suits training, where gradients of order \\(10^{-6}\\) and activations of order \\(10^{2}\\) coexist in the same computation.

Quantization, viewed from this angle, is a return to fixed point. A quantized tensor stores integers and an implicit scale. The difference from classic fixed-point arithmetic is that the scale is an arbitrary real number chosen for each tensor (or each slice of a tensor) to fit its observed values, where classic fixed point uses a power of two chosen once for the whole program. Chapter 4 defines that scale precisely, and Chapter 9 shows how integer hardware applies an arbitrary scale with a fixed-point multiplier and a shift.

## The IEEE 754 Binary Formats

The IEEE 754 standard defines how a binary floating-point number is laid out in memory and how arithmetic on it rounds. FP32 (single precision) is the reference format for this book, and the 16-bit formats follow the same structure with fewer bits.

### Sign, Exponent and Mantissa

An FP32 value occupies 32 bits divided into three fields, shown in Figure 2.1.

Figure 2.3 compares the signed and unsigned ranges at both bit widths.

```text
 bit 31 30           23 22                                          0
    +---+---------------+---------------------------------------------+
    | s |   exponent E  |              mantissa m                     |
    +---+---------------+---------------------------------------------+
     1 bit    8 bits                     23 bits
```

*Figure 2.1 — FP32 bit layout. The sign bit selects polarity, the biased exponent selects a power-of-two window, and the mantissa selects a position within that window.*

The **sign** bit \\(s\\) is 0 for positive values and 1 for negative ones. The **exponent** field \\(E\\) is an unsigned 8-bit integer that stores the true exponent \\(e\\) plus a fixed **bias** of 127, so \\(E = 127\\) means \\(e = 0\\), \\(E = 128\\) means \\(e = 1\\) and \\(E = 126\\) means \\(e = -1\\). Storing a biased unsigned exponent keeps the bit patterns of positive floats in the same order as their values, which lets hardware compare floats with integer comparators. The **mantissa** (also called the **significand**; the standard's formal name for the stored bits is the trailing significand field) holds the fractional digits of the number. This book uses "mantissa" for the stored field from here on, matching the M in format names such as E4M3.

A normalized binary number always has exactly one 1 before the binary point: \\(10.1_2\\) normalizes to \\(1.01_2 \times 2^{1}\\). Because that leading digit is always 1, IEEE 754 does not store it. This **implicit leading 1** gives FP32 24 bits of precision from 23 stored bits. For a normal number, the value is

\\[
v = (-1)^{s} \times \left(1 + \frac{m}{2^{23}}\right) \times 2^{E - 127},
\\]

where \\(m\\) is the mantissa field read as an unsigned integer. The factor in parentheses is the full significand, a number in \\([1, 2)\\).

### Encoding 2.5 and 0.1

Encoding 2.5 shows the fields at work. In binary, \\(2.5 = 10.1_2 = 1.01_2 \times 2^{1}\\). The sign is 0. The true exponent is 1, so the stored exponent is \\(1 + 127 = 128 = 10000000_2\\). The mantissa field holds the bits after the binary point, \\(01\\), padded with zeros to 23 bits. Packing the fields gives `0 10000000 01000000000000000000000`, or `0x40200000` in hexadecimal.

Most decimal fractions have no finite binary expansion, so their encodings are rounded. The value 0.1 is \\(1.6 \times 2^{-4}\\), and \\(0.6\\) in binary is the repeating pattern \\(0.10011001\ldots_2\\). The true exponent is \\(e=-4\\), so the biased exponent is \\(E=123=01111011_2\\). The 23-bit mantissa integer is \\(\mathrm{round}(0.6 \times 2^{23}) = \mathrm{round}(5{,}033{,}164.8)=5{,}033{,}165=0x4CCCCD\\). Packing the sign, exponent and mantissa gives `0 01111011 1001100…1101`, or `0x3DCCCCCD`. The stored value is \\(0.100000001490116\ldots\\), about \\(1.5 \times 10^{-9}\\) above 0.1.

### Zeros, Subnormals, Infinities and NaN

Two exponent values are reserved. When \\(E = 0\\), the number has no implicit leading 1 and the exponent is pinned at the smallest normal exponent:

\\[
v = (-1)^{s} \times \frac{m}{2^{23}} \times 2^{-126}.
\\]

With \\(m = 0\\) this encodes zero, and because the sign bit still exists, IEEE 754 has both \\(+0\\) and \\(-0\\), which compare equal. With \\(m \ne 0\\) it encodes a **subnormal** number. Subnormals fill the gap between zero and the smallest normal number \\(2^{-126} \approx 1.18 \times 10^{-38}\\) with values spaced exactly \\(2^{-149}\\) apart, the same spacing as the lowest normal window \\([2^{-126}, 2^{-125})\\). Their absolute spacing therefore stays constant as they approach zero, while their *relative* precision falls, because each step toward zero leaves fewer significant bits in the mantissa. The smallest subnormal, \\(2^{-149} \approx 1.4 \times 10^{-45}\\), has a single significant bit. Many accelerators flush subnormal inputs or results to zero for speed, which matters for tiny gradients in training and for the smallest values of a narrow format such as FP8.

When \\(E\\) is all ones (255 for FP32), the value is special. A zero mantissa encodes \\(\pm\infty\\), produced for example when a result overflows the largest finite value. A nonzero mantissa encodes NaN (not a number), the result of invalid operations such as \\(0/0\\) or \\(\infty - \infty\\). NaN propagates through every arithmetic operation it touches, which makes it a useful alarm in floating-point code. Integer formats have neither infinities nor NaN: an integer overflow produces a wrong but ordinary-looking number, a distinction that becomes important in Chapter 7.

| Exponent field \\(E\\) | Mantissa \\(m\\) | Meaning | FP32 example |
|---|---|---|---|
| 0 | 0 | \\(\pm 0\\) | `0x00000000`, `0x80000000` |
| 0 | nonzero | Subnormal, \\(\pm (m/2^{23}) \cdot 2^{-126}\\) | `0x00000001` \\(= 2^{-149}\\) |
| 1 to 254 | any | Normal, \\(\pm (1 + m/2^{23}) \cdot 2^{E-127}\\) | `0x40200000` \\(= 2.5\\) |
| 255 | 0 | \\(\pm\infty\\) | `0x7F800000` |
| 255 | nonzero | NaN | `0x7FC00000` |

*Table 2.1 — The five exponent and mantissa cases in IEEE binary32.*

Table 2.1 summarizes the IEEE cases; FP16 and BF16 use the same structure
with different field widths and biases. Listing 2.1 decodes an FP32 value
into its fields and classifies it.

```python
import struct

def decode_fp32(x: float):
    bits = struct.unpack(">I", struct.pack(">f", x))[0]
    sign = bits >> 31
    exp_field = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    if exp_field == 0xFF:                       # infinity or NaN
        kind = "nan" if mantissa else "inf"
        value = float("nan") if mantissa else (-1) ** sign * float("inf")
    elif exp_field == 0:
        # Zero or subnormal: no implicit 1.
        kind = "subnormal" if mantissa else "zero"
        value = (-1) ** sign * (mantissa / 2**23) * 2.0 ** -126
    else:                                       # normal: implicit leading 1
        kind = "normal"
        value = (-1) ** sign * (1 + mantissa / 2**23) * 2.0 ** (exp_field - 127)
    return f"0x{bits:08X}", sign, exp_field, mantissa, kind, value

print(decode_fp32(2.5))   # ('0x40200000', 0, 128, 2097152, 'normal', 2.5)
print(decode_fp32(0.1))   # 0x3DCCCCCD; exponent 123; mantissa 5033165
print(decode_fp32(1e-40)) # 0x000116C2; subnormal
```

*Listing 2.1 — Decoding the sign, exponent and mantissa fields of an FP32
value. The full file generalizes the decoder to other formats. Full code:
`code/ch02/fp_decode.py`.*

## Precision Varies with Magnitude

For a fixed true exponent \\(e\\), normal values lie in the window \\([2^{e}, 2^{e+1})\\), and the mantissa divides that window into \\(2^{23}\\) equal steps. The distance between adjacent representable values in the window is the **unit in the last place** (ULP):

\\[
\mathrm{ULP}(e) = 2^{e - p},
\\]

where \\(p\\) is the number of stored mantissa bits (23 for FP32). In \\([1, 2)\\) the FP32 ULP is \\(2^{-23} \approx 1.19 \times 10^{-7}\\); in \\([1024, 2048)\\) it is \\(2^{-13} \approx 1.22 \times 10^{-4}\\). The spacing doubles every time the exponent increases by one, so every window holds the same number of values while covering twice the span of the previous one.

The ULP grows in proportion to the value, so the *relative* spacing is nearly constant. Every value in the window is at least \\(2^e\\), while half an ULP is \\(2^{e-p-1}\\); therefore rounding to nearest has relative error at most \\(u=2^{-(p+1)}\\), called the unit roundoff. For FP32, \\(u=2^{-24} \approx 6.0 \times 10^{-8}\\). Its 24 bits of precision are 23 stored mantissa bits plus the implicit leading 1, giving \\(24\log_{10}2 \approx 7.2\\) decimal digits. An integer grid has constant absolute spacing and relative precision that degrades toward zero. Figure 2.2 contrasts the two.

```text
FP32 (spacing grows with magnitude):

  near 1.0                       near 1024
  |.|.|.|.|.|.|.|.|.|            |.......|.......|.......|
  ULP = 2^-23                    ULP = 2^-13 (1024x wider)

INT8 grid over a chosen range (constant spacing):

  |---|---|---|---|---|---|---|---|---|---|---|---|
  the same step everywhere inside the range; nothing outside it
```

*Figure 2.2 — Floating-point spacing grows with magnitude; an integer grid
uses one step size across its range.*

## The Floating-Point Formats of Deep Learning

Deep learning uses several floating-point formats that differ only in the widths of their exponent and mantissa fields. The exponent width sets the dynamic range; the mantissa width sets the precision within each window. Table 2.2 lists the properties that matter for quantization.

| Format | Sign / exponent / mantissa bits | Bias | Largest finite value |
|---|---|---:|---:|
| FP32 | 1 / 8 / 23 | 127 | \\(3.40 \times 10^{38}\\) |
| TF32 | 1 / 8 / 10 | 127 | \\(3.40 \times 10^{38}\\) |
| FP16 | 1 / 5 / 10 | 15 | 65,504 |
| BF16 | 1 / 8 / 7 | 127 | \\(3.39 \times 10^{38}\\) |

*Table 2.2 — Field widths, exponent bias and largest finite value for common
deep-learning formats.*

Table 2.2 shows that exponent width sets the format's range.

| Format | Smallest normal | Smallest subnormal | ULP at 1.0 | Decimal digits |
|---|---|---|---|---:|
| FP32 | \\(1.18 \times 10^{-38}\\) | \\(1.4 \times 10^{-45}\\) | \\(2^{-23} \approx 1.2 \times 10^{-7}\\) | 7.2 |
| TF32 | \\(1.18 \times 10^{-38}\\) | — | \\(2^{-10} \approx 9.8 \times 10^{-4}\\) | 3.3 |
| FP16 | \\(6.10 \times 10^{-5}\\) | \\(5.96 \times 10^{-8}\\) | \\(2^{-10} \approx 9.8 \times 10^{-4}\\) | 3.3 |
| BF16 | \\(1.18 \times 10^{-38}\\) | \\(9.2 \times 10^{-41}\\) | \\(2^{-7} = 0.0078125\\) | 2.4 |

*Table 2.3 — Small-value limits and precision of the same formats.*

Tables 2.2 and 2.3 compare range and precision. TF32 is an arithmetic mode,
not a storage format.

The dash for TF32's smallest subnormal means that TF32 has no stored
subnormal value. GPU instructions can apply flush-to-zero (FTZ), which
replaces subnormal results with zero, or denormals-are-zero (DAZ), which
interprets subnormal inputs as zero. These policies are instruction-specific; some FP16/FP8 conversion paths can
turn subnormal codes into zero. Check the target conversion and arithmetic
path when small values matter.

FP16 (IEEE half precision) keeps ten mantissa bits but only five exponent
bits. Its largest finite value is \\((2 - 2^{-10}) \times 2^{15} =
65{,}504\\). The overflow midpoint is \\((65{,}504 + 65{,}536)/2 = 65{,}520\\):
it lies halfway between the largest finite value and the next value the format
would have with one more exponent. Ties go to the even neighbor (see Rounding
Modes below), so 65,520 rounds to 65,536 and overflows to infinity; values
below the midpoint round to 65,504.
Activations inside large language models occasionally exceed this limit. At
the other end, small gradients in training fall below the smallest subnormal
and underflow to zero, which is why FP16 training uses loss scaling: it
multiplies the loss by a constant so that every gradient is scaled up into the
representable range, and divides the constant out before the weight update.

BF16 (bfloat16) makes the opposite trade. It keeps the full eight-bit exponent
of FP32, so it covers the same range and overflows only where FP32 would, but
it keeps only seven mantissa bits. Its ULP at 1.0 is 1/128, and between 256
and 512 consecutive BF16 values are 2 apart. The integer 257 is exactly
halfway between 256 and 258; ties go to the even value, so it rounds to 256
(see Rounding Modes). BF16 therefore cannot represent every integer above
256. Converting FP32 to BF16 drops the low 16 bits with rounding, which makes
the conversion cheap and explains the format's popularity for training and
inference.

TF32 is an internal format of NVIDIA tensor cores and never appears in memory: FP32 inputs are rounded to a 10-bit mantissa before multiplication, products accumulate in FP32, and the result is stored as FP32. It combines the range of FP32 with the precision of FP16.

These formats bracket the starting point of quantization. A model trained in BF16 already carries only about 2.4 decimal digits per value, and quantizing it to INT8 removes less information than the drop from FP32 to INT8 suggests. What INT8 removes that BF16 keeps is the exponent: the ability to represent a value of 0.001 and a value of 1,000 in the same tensor with similar relative precision.

## Rounding Modes

Every conversion to a coarser format must decide what to do with a value that falls between two representable neighbors. The rule is called the **rounding mode**, and the choice matters most for values that fall exactly halfway, called ties. The modes in common use are listed below.

- **Round half to even (RNE)** rounds to the nearest representable value and breaks ties toward the neighbor whose last digit is even. It is the IEEE 754 default for floating-point arithmetic.
- **Round half away from zero** rounds to the nearest value and breaks ties away from zero. It is the schoolbook rule and the behavior of C's `round()`.
- **Truncation (round toward zero)** discards the fractional part. It is what a C cast from float to integer does.
- **Floor (round toward negative infinity)** always rounds down.
- **Stochastic rounding** rounds up with probability equal to the fractional part and down otherwise, so the expected value of the result equals the input.

| Input | RNE | Half away from zero | Truncation | Floor |
|---|---|---|---|---|
| −2.5 | −2 | −3 | −2 | −3 |
| −1.5 | −2 | −2 | −1 | −2 |
| −0.5 | −0 | −1 | −0 | −1 |
| 0.5 | 0 | 1 | 0 | 0 |
| 1.5 | 2 | 2 | 1 | 1 |
| 2.5 | 2 | 3 | 2 | 2 |
| 2.6 | 3 | 3 | 2 | 2 |

*Table 2.4 — Outputs of the five rounding modes on representative values.*

Table 2.4 shows how the modes differ. Away from ties, RNE and half-away
agree; on ties, RNE alternates between rounding up and down, so the average
tie error is zero, while half-away moves ties outward and biases magnitudes
upward. Truncation shrinks magnitudes, and floor shifts values down by half a
step on average. With one million uniformly distributed inputs, the companion
code measures +0.50 mean magnitude error for half-away ties, −0.50 for
truncation, and −0.50 mean signed error for floor. The RNE tie error is zero;
the stochastic sample mean is within 0.01 of zero.
Chapter 6 shows how correlated errors accumulate in a dot product.

In this book \\(\mathrm{round}(\cdot)\\) means RNE unless a passage states otherwise, as recorded in Appendix C. NumPy's `np.rint`, PyTorch's `torch.round` and Python's built-in `round` all implement RNE. Ties are rare when real-valued data is divided by a scale, because the quotient almost never lands exactly on a half. They are common when an integer is divided by a power of two, as happens inside requantization, the integer conversion of a wide accumulator back to an 8-bit code, which is why runtimes that disagree on tie-breaking produce bit-different outputs (Chapter 9). Stochastic rounding appears in low-precision training, where its unbiasedness keeps small gradient updates from being rounded away (Chapter 19). Listing 2.2 implements each mode in NumPy.

```python
import numpy as np

x = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 2.6])

rne   = np.rint(x)                                  # round half to even
away  = np.sign(x) * np.floor(np.abs(x) + 0.5)      # round half away from zero
trunc = np.trunc(x)                                 # toward zero (C cast)
floor = np.floor(x)                                 # toward minus infinity

rng   = np.random.default_rng(0)
stoch = np.floor(x + rng.random(x.shape))

print(rne)    # [-2. -2. -0.  0.  2.  2.  3.]
print(away)   # [-3. -2. -1.  1.  2.  3.  3.]
print(trunc)  # [-2. -1. -0.  0.  1.  2.  2.]
print(floor)  # [-3. -2. -1.  0.  1.  2.  2.]
print(stoch)  # Seeded output is shown by the full program.
```

*Listing 2.2 — The five rounding modes applied to the same inputs. Full code:
`code/ch02/rounding_modes.py`.*

## Integer Formats

A \\(b\\)-bit integer format has \\(L = 2^{b}\\) distinct bit patterns, called **codes** in a quantization context. An **unsigned** format (UINT8, UINT4) assigns them to the values \\(0\\) through \\(2^{b} - 1\\). A **signed** format assigns them to negative and non-negative values using **two's complement**, the encoding every modern processor uses. In two's complement the top bit has weight \\(-2^{b-1}\\) and the remaining bits have their usual positive weights. For INT8, the pattern `11111011` is \\(-128 + 64 + 32 + 16 + 8 + 2 + 1 = -5\\). Negation inverts all bits and adds one, and addition, subtraction and multiplication use the same circuits as unsigned arithmetic, which is why two's complement won.

| Format | Bits \\(b\\) | Codes \\(L\\) | Minimum | Maximum |
|---|---|---|---|---|
| UINT4 | 4 | 16 | 0 | 15 |
| INT4 | 4 | 16 | −8 | 7 |
| UINT8 | 8 | 256 | 0 | 255 |
| INT8 | 8 | 256 | −128 | 127 |
| INT16 | 16 | 65,536 | −32,768 | 32,767 |
| INT32 | 32 | \\(2^{32}\\) | −2,147,483,648 | 2,147,483,647 |

*Table 2.5 — Code ranges for the integer types used in this book.*

Table 2.5 lists the integer types used in this book. A signed \\(b\\)-bit
two's-complement format covers \\(-2^{b-1}\\) through \\(2^{b-1}-1\\). Its
range is asymmetric: INT8 reaches −128 but only +127, so negating −128
overflows. Chapter 4 explains why symmetric quantization often avoids code
−128, and Chapter 7 uses \\((-128) \times (-128)=16{,}384\\) when sizing an
accumulator. Signed and unsigned formats of the same width have the same
number of codes, with different integer interpretations.

Integer arithmetic has no infinity. When a two's-complement sum exceeds the
maximum, the result **wraps around**: in INT8, \\(127 + 1\\) yields \\(-128\\).
Some instructions **saturate** instead, clamping the result to the nearest
representable extreme, so that \\(127 + 1\\) yields 127. Conversion from
floating point to integer is also unforgiving. In C, converting an out-of-range
float to an integer type is undefined behavior; in NumPy, casting
`[300.0, -200.0]` to `int8` produced `[44, 56]` on the test machine, the low
eight bits of each value. Quantizers therefore clamp values to the target
range before casting, a step that Chapter 3 introduces as clipping.

```text
8-bit formats (256 codes):
  UINT8   [0] ----------------------------------------------------> [255]
  INT8 [-128] ------------------------> 0 -----------------------> [127]

4-bit formats (16 codes):
  UINT4   [0] ------> [15]
  INT4   [-8] --> 0 --> [7]
```

*Figure 2.3 — Signed and unsigned integer ranges. Both 8-bit formats have
256 codes; both 4-bit formats have 16.*

## A Preview of 8-Bit Floating Point

Between the 16-bit floating-point formats and the integer formats sits 8-bit floating point (FP8). An FP8 value has a sign bit and splits its remaining seven bits between exponent and mantissa. The E4M3FN variant departs from IEEE 754: it has no infinities and uses the all-ones exponent for finite numbers, reserving only the all-ones mantissa pattern for NaN. Its largest finite value is \\(1.75 \times 2^{8}=448\\), while an IEEE-style E4M3 would stop at 240. E5M2 follows the IEEE special-exponent rule, so its largest finite value is \\(1.75 \times 2^{15}=57{,}344\\). FP8 variants and their scaling recipes are covered in Chapter 19.

FP8 tensors also carry a scale to cover the range of a tensor. Their grid is non-uniform, with fine spacing near zero and coarse spacing at large magnitudes, as Chapter 3 describes.

Table 2.6 previews the narrow floating-point element and scale formats used
later in the book. Chapter 19 gives their encoding details.

| Format | Fields and policy | Largest finite magnitude | Chapter |
|---|---|---:|---|
| E2M1 (FP4) | Sign, 2 exponent, 1 mantissa; no Inf/NaN | 6 | 19 |
| E2M3 (FP6) | Sign, 2 exponent, 3 mantissa; no Inf/NaN | 7.5 | 19 |
| E3M2 (FP6) | Sign, 3 exponent, 2 mantissa; no Inf/NaN | 28 | 19 |
| E4M3FN | Bias 7; no Inf; all-ones mantissa is NaN | 448 | 19 |
| E4M3FNUZ | Bias 8; no Inf; negative-zero pattern is NaN | 240 | 19 |
| E5M2 | IEEE-style Inf/NaN exponent pattern | 57,344 | 19 |
| E8M0 | Unsigned power-of-two scale; no zero; 0xFF is NaN | \\(2^{127}\\) | 19 |

*Table 2.6 — Compact floating-point element formats and the E8M0 scale
format. FP4/FP6 values are symmetric; E8M0 has no sign or mantissa.*

Source: Open Compute Project (2023), for the MX element and scale encodings.

E2M1's positive values are \\(\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}\\), with the
corresponding negative values encoded by the sign bit.
E8M0 codes 0 through 254 represent \\(2^{-127}\\) through \\(2^{127}\\), with
code 255 reserved for NaN. Listing 2.3 enumerates small-format values and
checks the E4M3 maxima.

```python
def minifloat_values(e_bits, m_bits, bias, top="ieee"):
    values = []
    for exponent in range(2 ** e_bits):
        for mantissa in range(2 ** m_bits):
            if exponent == 2 ** e_bits - 1 and top == "ieee":
                continue
            if (top == "fn" and exponent == 2 ** e_bits - 1
                    and mantissa == 2 ** m_bits - 1):
                continue
            if exponent == 0:
                value = mantissa / 2 ** m_bits * 2 ** (1 - bias)
            else:
                value = (1 + mantissa / 2 ** m_bits) * 2 ** (exponent - bias)
            values.append(value)
    return sorted(set(values))
```

*Listing 2.3 — Enumerating positive values in small floating-point formats.
Full code: `code/ch02/minifloats.py`.*

## Summary

Fixed-point formats spend all their bits on uniformly spaced values in a fixed range; floating-point formats spend some bits on an exponent so that spacing scales with magnitude and relative precision stays nearly constant. In IEEE 754 binary formats, a sign bit, a biased exponent and a mantissa with an implicit leading 1 encode normal values; an all-zeros exponent encodes zeros and evenly spaced subnormals, and an all-ones exponent encodes infinities and NaN. The ULP, \\(2^{e-p}\\), measures the local spacing.

FP32, TF32, FP16 and BF16 differ only in field widths. FP16 trades range for precision and overflows above 65,504; BF16 keeps FP32's range with only seven mantissa bits, so it cannot represent 257. Rounding to a coarser format needs a rounding mode, and this book uses round half to even unless stated, because it is unbiased on ties. Integer formats provide \\(2^{b}\\) codes in an unsigned or two's-complement range, have no infinities, and wrap or saturate on overflow.

A quantized tensor is an integer tensor plus a scale, a return to fixed point with an adaptable scale. The next step is to decide which real values the integer codes should stand for. Chapter 3 lays the integer codes onto the real line as a quantization grid and examines the trade-off between the range that grid covers and the resolution it provides.

## Further Reading

- IEEE (2019). *IEEE Standard for Floating-Point Arithmetic*. IEEE Std 754-2019.
- Goldberg, D. (1991). *What Every Computer Scientist Should Know About Floating-Point Arithmetic*. ACM Computing Surveys, 23(1).
- Micikevicius, P., et al. (2018). *Mixed Precision Training*. International Conference on Learning Representations (ICLR).
- Kalamkar, D., et al. (2019). *A Study of BFLOAT16 for Deep Learning Training*. arXiv:1905.12322.
- Micikevicius, P., et al. (2022). *FP8 Formats for Deep Learning*. arXiv:2209.05433.
- Open Compute Project. (2023). *Microscaling Formats (MX) Specification*. OCP.
- NVIDIA. (2026). *Parallel Thread Execution ISA, Version 9.5*. Documentation.
