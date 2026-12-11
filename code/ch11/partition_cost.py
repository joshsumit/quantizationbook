"""Chapter 11, Listing 11.6: count fallback tensor and device-boundary bytes."""
from math import prod


def fallback_bytes(elements):
    """Return conversion, operator, requantization and transfer byte counts."""
    int8_bytes = elements
    fp32_bytes = 4 * elements
    convert = int8_bytes + fp32_bytes
    operation = 2 * fp32_bytes
    requantize = fp32_bytes + int8_bytes
    device_transfer = 2 * int8_bytes
    return convert, operation, requantize, device_transfer


if __name__ == "__main__":
    total = 0
    for name, shape in (("LayerNorm", (1, 64)), ("GELU", (1, 256))):
        convert, op, requant, transfer = fallback_bytes(prod(shape))
        cost = convert + op + requant + transfer
        total += cost
        print(name, convert, op, requant, transfer, cost)
    print("fallback total:", total, "bytes")
    assert total == 6400
