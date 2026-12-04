# Hand-Worked Mathematical Examples of Morphological Operations

## 1. Objective

The objective of this example is to manually demonstrate three fundamental morphological operations used in binary image processing:

1. Erosion
2. Dilation
3. Opening

These operations are applied to a binary image using a 3×3 Structuring Element (SE).

The purpose is to understand how morphological operations affect foreground regions and how they can be used to remove isolated noise from binary lesion masks before lesion area calculation and segmentation evaluation.

---

## 2. Given Data

### 2.1 Input Binary Matrix (A)

Consider the following 7×7 binary image:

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

Where:

- 1 represents a foreground pixel.
- 0 represents a background pixel.
- The isolated foreground pixel at position (1,7) represents noise.

### 2.2 Structuring Element (B)

A 3×3 square Structuring Element is used:

```text
B =

1 1 1
1 1 1
1 1 1
```

### 2.3 Processing Parameters

| Parameter | Value |
|---|---|
| Input image size | 7×7 |
| Structuring Element | 3×3 |
| Anchor point | Center (1,1) |
| Border handling | Zero Padding |
| Input type | Binary (0 and 1) |

Coordinates are represented using one-based indexing in the manual calculations.

---

## 3. Erosion Operation

### 3.1 Definition

Erosion reduces the size of foreground regions by removing pixels that cannot completely contain the Structuring Element.

A pixel in the output remains 1 only when all corresponding pixels under the 3×3 Structuring Element are equal to 1.

Mathematically:

\[
A \ominus B
\]

### 3.2 Manual Calculation

The 3×3 Structuring Element is moved across the input matrix.

For each position:

- If all 9 corresponding pixels are 1, the output pixel is 1.
- If at least one corresponding pixel is 0, the output pixel is 0.

**Example 1: Position (3,3)**

The corresponding 3×3 neighborhood is:

```text
1 1 1
1 1 1
1 1 1
```

All elements are 1.

Therefore:

\[
E(3,3)=1
\]

**Example 2: Position (2,2)**

The corresponding neighborhood is:

```text
0 0 0
0 1 1
0 1 1
```

Not all elements are 1.

Therefore:

\[
E(2,2)=0
\]

### 3.3 Resulting Erosion Matrix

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

### 3.4 Observation

Erosion reduces the original 5×5 foreground region to a 3×3 region.

The isolated foreground pixel is also removed because it cannot contain the complete Structuring Element.

---

## 4. Dilation Operation

### 4.1 Definition

Dilation expands foreground regions by adding pixels to their boundaries.

A pixel in the output becomes 1 if at least one corresponding pixel under the Structuring Element overlaps a foreground pixel.

Mathematically:

\[
A \oplus B
\]

### 4.2 Manual Calculation

The 3×3 Structuring Element is moved across the input matrix.

For each position:

- If at least one corresponding pixel is 1, the output pixel is 1.
- If all corresponding pixels are 0, the output pixel is 0.

**Example 1: Position (1,1)**

The corresponding neighborhood contains foreground pixels:

```text
0 0 0
0 0 1
0 1 1
```

At least one element is 1.

Therefore:

\[
D(1,1)=1
\]

**Example 2: Position (7,7)**

The corresponding neighborhood contains foreground pixels from the lower-right boundary of the original region.

Therefore:

\[
D(7,7)=1
\]

### 4.3 Resulting Dilation Matrix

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

### 4.4 Observation

Dilation expands the foreground region.

With the selected input matrix and 3×3 Structuring Element, the expanded foreground covers the complete 7×7 image.

---

## 5. Opening Operation

### 5.1 Definition

Opening is a morphological operation consisting of two consecutive steps:

1. Erosion
2. Dilation

The same Structuring Element is used in both steps.

Mathematically:

\[
A \circ B = (A \ominus B) \oplus B
\]

Opening is commonly used to remove small isolated foreground objects while preserving larger connected regions.

### 5.2 Step 1: Apply Erosion

The erosion result is:

```text
0 0 0 0 0 0 0
0 0 0 0 0 0 0
0 0 1 1 1 0 0
0 0 1 1 1 0 0
0 0 1 1 1 0 0
0 0 0 0 0 0 0
0 0 0 0 0 0 0
```

### 5.3 Step 2: Apply Dilation

Dilation is applied to the erosion result using the same 3×3 Structuring Element.

This restores the original 5×5 connected foreground region.

### 5.4 Final Opening Matrix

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

### 5.5 Observation

The isolated foreground pixel is removed, while the main connected foreground region is preserved.

Therefore, Opening successfully removes the isolated noise in this example.

---

## 6. Comparison of Morphological Operations

| Operation | Main Effect | Result |
|---|---|---|
| Erosion | Shrinks foreground regions | 3×3 region |
| Dilation | Expands foreground regions | 7×7 region |
| Opening | Removes isolated foreground noise | 5×5 region |

---

## 7. Conclusion

This hand-worked example demonstrates the mathematical behavior of three morphological operations on a binary image.

- **Erosion:** Reduces foreground regions and removes small structures.
- **Dilation:** Expands foreground regions by adding pixels to their boundaries.
- **Opening:** Combines erosion and dilation to remove isolated foreground noise while preserving the main connected region.

These operations are relevant to the project's binary lesion-mask processing stage.

They help illustrate how morphological processing can refine binary masks before calculating lesion area and evaluating segmentation performance using metrics such as Intersection over Union (IoU).

**Note:** This is a manually calculated educational example. Actual project results must be obtained by applying the implemented morphological operations to the dataset masks.
