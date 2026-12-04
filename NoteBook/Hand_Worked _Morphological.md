# Hand-Worked Mathematical Example of Morphological Operations

## 1. Problem Statement

Given a 7×7 binary image matrix A:

```text
A =

0 0 0 0 0 0 1
0 1 1 1 1 1 0
0 1 1 1 1 1 0
0 1 1 1 1 1 0
0 1 1 1 1 1 0
0 1 1 1 1 1 0
0 0 0 0 0 0 0
```

And a 3×3 Structuring Element B:

```text
B =

1 1 1
1 1 1
1 1 1
```

**Given Parameters:**

- Image size: 7×7
- Structuring Element: 3×3
- Anchor point: Center (1,1), zero-based indexing
- Border handling: Zero Padding
- Image type: Binary Image

**Required:**

1. Calculate Erosion (A ⊖ B).
2. Calculate Dilation (A ⊕ B).
3. Calculate Opening (A ○ B).
4. Show the mathematical calculations and final output matrices.
5. Explain the effect of each operation.

---

## 2. Solution

### 2.1 Erosion

**Definition:**

Erosion sets the output pixel to 1 only when all pixels covered by the Structuring Element are 1.

\[
E(r,c)=
\begin{cases}
1 & \text{if all 9 pixels are 1}\\
0 & \text{otherwise}
\end{cases}
\]

**Manual Calculation – Example 1:**

At position (3,3), the 3×3 neighborhood is:

```text
1 1 1
1 1 1
1 1 1
```

All values are 1.

\[
E(3,3)=1
\]

**Manual Calculation – Example 2:**

At position (2,2), the neighborhood is:

```text
0 0 0
0 1 1
0 1 1
```

Not all values are 1.

\[
E(2,2)=0
\]

**Final Erosion Result:**

```text
A ⊖ B =

0 0 0 0 0 0 0
0 0 0 0 0 0 0
0 0 1 1 1 0 0
0 0 1 1 1 0 0
0 0 1 1 1 0 0
0 0 0 0 0 0 0
0 0 0 0 0 0 0
```

**Observation:**

The original 5×5 foreground region is reduced to a 3×3 region. The isolated pixel is removed.

---

### 2.2 Dilation

**Definition:**

Dilation sets the output pixel to 1 if at least one pixel covered by the Structuring Element is 1.

\[
D(r,c)=
\begin{cases}
1 & \text{if at least one pixel is 1}\\
0 & \text{otherwise}
\end{cases}
\]

**Manual Calculation – Example 1:**

At position (1,1), the neighborhood with zero padding is:

```text
0 0 0
0 1 1
0 1 1
```

At least one value is 1.

\[
D(1,1)=1
\]

**Manual Calculation – Example 2:**

At position (7,7), the neighborhood contains the foreground pixel at position (6,6).

Therefore:

\[
D(7,7)=1
\]

**Final Dilation Result:**

```text
A ⊕ B =

1 1 1 1 1 1 1
1 1 1 1 1 1 1
1 1 1 1 1 1 1
1 1 1 1 1 1 1
1 1 1 1 1 1 1
1 1 1 1 1 1 1
1 1 1 1 1 1 1
```

**Observation:**

The original 5×5 foreground region expands in all directions and covers the complete 7×7 image.

---

### 2.3 Opening

**Definition:**

Opening consists of two consecutive operations:

1. Erosion.
2. Dilation.

The same Structuring Element is used in both operations.

\[
A\circ B=(A\ominus B)\oplus B
\]

**Step 1: Apply Erosion**

```text
0 0 0 0 0 0 0
0 0 0 0 0 0 0
0 0 1 1 1 0 0
0 0 1 1 1 0 0
0 0 1 1 1 0 0
0 0 0 0 0 0 0
0 0 0 0 0 0 0
```

**Step 2: Apply Dilation**

Apply the same 3×3 Structuring Element to the erosion result.

The 3×3 foreground region expands back to a 5×5 region.

**Final Opening Result:**

```text
A ○ B =

0 0 0 0 0 0 0
0 1 1 1 1 1 0
0 1 1 1 1 1 0
0 1 1 1 1 1 0
0 1 1 1 1 1 0
0 1 1 1 1 1 0
0 0 0 0 0 0 0
```

**Observation:**

The isolated foreground pixel is removed, while the main connected foreground region is preserved.

---

## 3. Comparison of Results

| Operation | Foreground Pixels | Effect |
|---|---:|---|
| Original Image | 26 | Initial binary image |
| Erosion | 9 | Shrinks foreground |
| Dilation | 49 | Expands foreground |
| Opening | 25 | Removes isolated noise |

## 4. Conclusion

This example demonstrates the mathematical behavior of three morphological operations.

- Erosion reduces the size of foreground regions.
- Dilation expands foreground regions.
- Opening removes isolated foreground pixels while preserving the main connected region.

These operations are relevant to the binary lesion-mask refinement stage of the Digital Image Processing project.

The refined masks can subsequently be used for lesion area calculation and segmentation evaluation using metrics such as Intersection over Union (IoU).

**Note:** This is a manually calculated educational example. The
