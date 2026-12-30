"""Frozen LS10 assignments. Depth order fixes initial array indices."""
DEPTHS = {10: [7,8,9], 20: [12,11,13,10], 40: [14,15,16], 80: [18,19,20]}
LENGTHS = {10:(65,97,129), 20:(65,97,129), 40:(49,65,97), 80:(33,49,65)}
LEVELS = {10:(40,50), 20:(40,50), 40:(40,50), 80:(30,40,50)}
# Relative to the fitted reference. Scale LR by this factor and WD by its inverse.
LR_SHIFT = {10:2**0.5, 20:2**0.5, 40:2**0.5, 80:1.0}
# U10 and U20 D10–11 exceeded H100 memory with upstream microbatches.
MICRO = {7:30, 8:30, 9:30, 10:30, 11:30, 12:30, 13:24,
         14:24, 15:24, 16:24, 18:20, 19:20, 20:12}


def micro_options(depth):
    first=MICRO[depth]
    if depth in DEPTHS[10] or depth in DEPTHS[20]:
        return tuple(b for b in (30,24,20,16,12) if b<=first)
    return (first,)
