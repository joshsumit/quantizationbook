"""Chapter 20, Listing 20.4: emulate the packed INT4-to-FP16 magic-number path.

The mask keeps one unsigned code in each 16-bit halfword. OR-ing with the
FP16 encoding of 1024 and subtracting 1032 recovers signed codes offset by 8.
"""
import numpy as np


def decode_pair(word):
    """Return two signed INT4 values from one pre-permuted 32-bit word."""
    word = np.uint32(word)
    bits = (word & np.uint32(0x000F000F)) | np.uint32(0x64006400)
    pair = np.array([bits], dtype=np.uint32).view(np.float16)
    return pair - np.float16(1032)


def pack_pair(q0, q1):
    """Pack signed INT4 values as offset-8 codes in halfword-low nibbles."""
    u0, u1 = (q0 & 15) ^ 8, (q1 & 15) ^ 8
    return (u1 << 16) | u0


if __name__ == "__main__":
    word = pack_pair(3, -5)
    decoded = decode_pair(word)
    print(f"word 0x{word:08X} -> FP16 pair {decoded.tolist()}")
    assert word == 0x0003000B
    assert np.array_equal(decoded, [3.0, -5.0])

    for q0 in range(-8, 8):
        for q1 in range(-8, 8):
            assert np.array_equal(decode_pair(pack_pair(q0, q1)), [q0, q1])
    print("all 256 signed INT4 pairs pass")
