Yes — I strongly recommend explicitly stating that the real-valued range must be selected before the quantization scale and zero-point can be calculated. Your current Section 3 implies this, but it does not establish it clearly enough as a procedural step.

The important distinction is that the integer format determines the available codes, but it does not determine which real-valued interval those codes will represent. That interval is a separate design or calibration decision.

## Suggested revision to Section 3

I would restructure the opening to introduce the process in the correct order:

Writing

## 3\. Quantization Range and Resolution




## Why this change improves the chapter

I would make three specific improvements.

1\. Establish the sequence explicitly. The reader understands that range selection comes before calculating the scale $S$ and zero-point $Z$. The scale is derived from the selected range; it does not independently determine the range.

2\. Separate integer capacity from real-valued coverage. An INT8 format always provides 256 distinct bit patterns, but those codes can represent different real-valued intervals depending on the quantization parameters.

3\. Introduce calibration without overgeneralizing. Calibration is commonly used for activations, but it is not the only way to choose a range. Weight quantization can use the observed weight extrema, a symmetric maximum-absolute-value range, or clipping-based methods.

## One additional refinement I recommend

Your current Section 3 repeats the same range–resolution explanation in the opening paragraphs, under The Range–Precision Trade-Off, and again in the concluding paragraph. With the revised opening, you can shorten the first subsection and let the numerical examples demonstrate the trade-off.

I would also change this sentence in Section 4:

> Given a target calibration interval $[r_{\min},r_{\max}]$ and integer bounds $[q_{\min},q_{\max}]$:

to:

> Given a selected real-valued interval $[r_{\min},r_{\max}]$ and the integer bounds $[q_{\min},q_{\max}]$, the affine quantization parameters are calculated as follows:

This wording is more accurate because the interval need not always come from calibration.

My recommendation: Make the range-selection step explicit in Section 3, retain calibration as a separate subsection explaining how that range can be estimated, and use Section 4 to derive the scale and zero-point from the already selected range. That gives the chapter a clear conceptual progression:

Integer format → real-range selection → scale and zero-point → quantization and dequantization.