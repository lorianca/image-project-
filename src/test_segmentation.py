"""NumPy-vs-OpenCV and bad-input checks: python src/test_segmentation.py"""
import cv2
import numpy as np

import segmentation as seg


def test_all():
    tiny = np.zeros((5, 5), np.uint8)
    # Bad inputs must raise ValueError
    for bad in (lambda: seg.edge_mask(tiny, percentile=101),
                lambda: seg.gradient_magnitude(tiny, "abc"),
                lambda: seg.edge_response(tiny, "log", sigma=-1),
                lambda: seg.line_mask(tiny, "wrong"),
                lambda: seg.hough_accumulator(np.zeros(5)),
                lambda: seg.global_threshold(tiny, 300),
                lambda: seg.adaptive_mean(tiny, foreground="x"),
                lambda: seg.edge_linking(tiny, gap=-1),
                lambda: seg.hough_lines(tiny, max_lines=0)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("bad input accepted")
    rng = np.random.default_rng(281)
    for _ in range(20):
        a = rng.integers(0, 256, (48, 64), np.uint8)
        t, _m = cv2.threshold(a, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        assert seg.otsu_threshold(a) == int(t)
        for fg, kind in (("bright", cv2.THRESH_BINARY), ("dark", cv2.THRESH_BINARY_INV)):
            ref = cv2.adaptiveThreshold(a, 1, cv2.ADAPTIVE_THRESH_MEAN_C, kind, 11, 5)
            assert np.array_equal(seg.adaptive_mean(a, 11, 5, fg), ref)
        ref = cv2.magnitude(
            cv2.Sobel(a, cv2.CV_64F, 1, 0, borderType=cv2.BORDER_REFLECT),
            cv2.Sobel(a, cv2.CV_64F, 0, 1, borderType=cv2.BORDER_REFLECT))
        assert np.abs(seg.gradient_magnitude(a) - ref).max() < 1e-9

        assert np.array_equal(seg.global_threshold(a, 127),
                              cv2.threshold(a, 127, 1, cv2.THRESH_BINARY)[1])
        lap = cv2.Laplacian(a, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT)
        assert np.array_equal(seg.edge_response(a, "laplacian"), np.abs(lap))
        # Every mask against filter2D; the 2 x 2 Roberts masks are anchored top-left
        kernels = [k for pair in seg.KERNELS.values() for k in pair]
        for k in kernels + list(seg.LINE_KERNELS.values()):
            anchor = (0, 0) if k.shape == (2, 2) else (-1, -1)
            ref = cv2.filter2D(a, cv2.CV_64F, k.astype(np.float64), anchor=anchor,
                               borderType=cv2.BORDER_REFLECT)
            assert np.array_equal(seg.correlate(a, k), ref)


def test_detectors_by_hand():
    """Small hand-worked cases for point, line, edge, linking, Hough and baselines."""
    # Point: one bright pixel -> |response| 800 at the centre, 100 at its 8 neighbours
    dot = np.zeros((5, 5), np.uint8)
    dot[2, 2] = 100
    assert seg.point_mask(dot, 800)[2, 2] == 1 and seg.point_mask(dot, 800).sum() == 1
    assert seg.point_mask(dot, 100).sum() == 9
    assert seg.point_mask(dot, 801).sum() == 0
    # Line: a bright horizontal row responds to the horizontal mask only
    row = np.zeros((7, 7), np.uint8)
    row[3, :] = 50
    line_result = seg.line_mask(row, "horizontal", 100)
    assert line_result[3, :].all() and line_result.sum() >= 7
    assert line_result[:2, :].sum() == 0
    assert seg.line_mask(row, "vertical", 100)[3, 3] == 0
    # Edge mask: keeps the strongest (100 - percentile) % and never a zero response
    step = np.zeros((8, 8), np.uint8)
    step[:, 4:] = 200
    edges = seg.edge_mask(step, "sobel", 75)
    assert edges.dtype == np.uint8 and set(np.unique(edges)) <= {0, 1}
    assert edges[:, 3:5].all() and not edges[:, :2].any()
    assert seg.edge_mask(np.full((6, 6), 9, np.uint8), "sobel", 50).sum() == 0
    # LoG: blur first, then |Laplacian|, equal to the same steps done by hand
    img = np.random.default_rng(1).integers(0, 256, (20, 20), np.uint8)
    blur = cv2.GaussianBlur(img, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
    lap = cv2.Laplacian(blur, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT)
    assert np.array_equal(seg.edge_response(img, "log"), np.abs(lap))
    # Edge linking: two edge pixels 3 apart on a row are joined (gap 5), not at gap 2
    sq = np.zeros((9, 9), np.uint8)
    sq[:, 4:] = 255
    # Break a vertical step edge and verify that linking adds pixels in the gap.
    sq[6:9, 4:] = 0
    gx, gy = (seg.correlate(sq, k) for k in seg.KERNELS["sobel"])
    original_edges = np.hypot(gx, gy) >= 100
    linked = seg.edge_linking(sq, threshold=100, angle=90,
                              tolerance=45, gap=5)
    assert linked.dtype == np.uint8
    assert np.any((linked > 0) & ~original_edges)
    assert linked[6:9, 3:5].any()
    assert seg.edge_linking(np.zeros((6, 6), np.uint8)).sum() == 0
    # Hough: a vertical line x = 10 on a 30 x 30 mask peaks at rho = 10, theta = 0
    mask = np.zeros((30, 30), np.uint8)
    mask[:, 10] = 1
    votes, offset = seg.hough_accumulator(mask)
    r, th = np.unravel_index(np.argmax(votes), votes.shape)
    assert (r - offset, th) == (10, 0) and votes.max() == 30
    found = seg.hough_lines(mask, threshold=20, max_lines=3)
    assert found[0] == (10, 0, 30)
    assert seg.hough_mask(np.zeros((10, 10), np.uint8), 5).sum() == 0
    # Baselines: trivial is T = 127; simple is Otsu then one 3 x 3 opening
    g = np.zeros((10, 10), np.uint8)
    g[2:8, 2:8] = 200
    g[0, 0] = 255  # isolated pixel, removed by the opening
    assert np.array_equal(seg.trivial_baseline(g), (g > 127).astype(np.uint8))
    simple = seg.simple_baseline(g)
    assert simple[0, 0] == 0 and simple[4, 4] == 1
    # IoU: 2 shared pixels of 4 in the union; 127 (healthy leaf) counts as background
    a = np.array([[1, 1, 0], [0, 0, 0]])
    b = np.array([[0, 255, 255], [0, 127, 0]])
    assert abs(seg.iou(a, b) - 1 / 3) < 1e-12
    assert seg.iou(np.zeros((2, 2)), np.zeros((2, 2))) == 1.0




# Verify Gaussian adaptive threshold against OpenCV.
def test_added_gaussian_and_public_apis():
    rng = np.random.default_rng(91)
    image = rng.integers(0, 256, (32, 40), dtype=np.uint8)
    for foreground, mode in (("bright", cv2.THRESH_BINARY),
                             ("dark", cv2.THRESH_BINARY_INV)):
        expected = cv2.adaptiveThreshold(
            image, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, 11, 5
        )
        assert np.array_equal(seg.adaptive_gaussian(image, 11, 5, foreground),
                              (expected > 0).astype(np.uint8))
    assert seg.edge_mask(np.full((8, 8), 10, np.uint8), "sobel", 50).sum() == 0
    assert seg.hough_accumulator(np.zeros((5, 5), np.uint8))[0].sum() == 0


# Regression checks for public APIs and labelled-mask IoU.
def test_cleaned_regressions():
    flat = np.full((8, 8), 9, np.uint8)
    assert seg.edge_mask(flat, "sobel", 50).sum() == 0
    dot = np.zeros((5, 5), np.uint8); dot[2, 2] = 100
    assert seg.point_mask(dot, 800).sum() == 1
    row = np.zeros((7, 7), np.uint8); row[3, :] = 50
    line_result = seg.line_mask(row, "horizontal", 100)
    assert line_result[3, :].all() and line_result.sum() >= 7
    assert line_result[:2, :].sum() == 0
    assert abs(seg.iou(np.array([[1, 1, 0], [0, 0, 0]]),
                       np.array([[0, 255, 255], [0, 127, 0]])) - 1/3) < 1e-12


def test_selected_setting_and_hough_against_references():
    """Adaptive mean at the selected setting (negative C, large blocks), Hough vs
    scikit-image, and hough_mask voting on edges rather than on raw pixels."""
    rng = np.random.default_rng(7)
    a = rng.integers(0, 256, (120, 140), np.uint8)
    for block in (15, 31, 61, 101):
        for c in (-12, -8, -5, -3, 5):
            for fg, kind in (("bright", cv2.THRESH_BINARY), ("dark", cv2.THRESH_BINARY_INV)):
                ref = cv2.adaptiveThreshold(a, 1, cv2.ADAPTIVE_THRESH_MEAN_C, kind, block, c)
                assert np.array_equal(seg.adaptive_mean_numpy(a, block, c, fg), ref)
    mask = rng.random((40, 50)) < 0.1
    votes, _ = seg.hough_accumulator(mask)
    try:
        from skimage.transform import hough_line
    except ImportError:
        print("scikit-image not installed: Hough comparison skipped")
    else:
        ref = hough_line(mask, theta=np.deg2rad(np.arange(180)))[0]
        assert np.array_equal(votes.astype(np.int64), ref.astype(np.int64))
    # A bright square on a dark field: the result stays on its edge pixels
    img = np.zeros((60, 60), np.uint8)
    img[15:45, 15:45] = 200
    out = seg.hough_mask(img, 20)
    assert out.sum() > 0 and out.mean() < 0.2
    assert not (out.astype(bool) & ~seg.edge_mask(img, "sobel", 95).astype(bool)).any()
    assert seg.hough_mask(img, 10_000).sum() == 0


# Execute the complete test suite after all test functions are defined.
if __name__ == "__main__":
    test_all()
    test_detectors_by_hand()
    test_added_gaussian_and_public_apis()
    test_cleaned_regressions()
    test_selected_setting_and_hough_against_references()
    print("all segmentation checks passed")
