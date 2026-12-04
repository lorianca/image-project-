# Hand-worked example: IoU and infection ratio

GT lesion (4x4):
0 1 1 0 / 0 1 1 0 / 0 0 1 0 / 0 0 0 0

Prediction (4x4):
0 1 0 0 / 0 1 1 1 / 0 0 1 0 / 0 0 0 0

Leaf mask: rows 0-2 all ones, row 3 all zeros (12 pixels)

Intersection = 4
Union = |GT| + |Pred| - Intersection = 5 + 5 - 4 = 6
IoU = 4 / 6 = 0.6667

Infection ratio (GT) = 5 / 12 = 0.4167
Infection ratio (Pred) = 5 / 12 = 0.4167

Verified against src/metrics.py: same values.
