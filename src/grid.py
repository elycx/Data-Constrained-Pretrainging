"""Frozen LS10 assignments. Depth order fixes initial array indices."""
DEPTHS = {10: [7,8,9], 20: [12,11,13,10], 40: [14,15,16], 80: [18,19,20]}
LENGTHS = {10:(65,97,129), 20:(65,97,129), 40:(49,65,97), 80:(33,49,65)}
LEVELS = (30,40,50)
# U10: upstream's 48/48/40 exhausted H100 memory during the FA3 backward check.
MICRO = {7:30, 8:30, 9:30, 10:40, 11:40, 12:30, 13:30,
         14:24, 15:24, 16:24, 18:20, 19:20, 20:12}
