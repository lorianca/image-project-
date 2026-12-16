import cv2
import numpy as np
import pytest

import enhancement


# =========================================================
# 1. Gamma Correction Tests
# =========================================================

def test_gamma_correction_identity():
    img = np.array([
        [[0, 50, 100], [150, 200, 255]]
    ], dtype=np.uint8)

    actual = enhancement.gamma_correction(img, gamma=1.0)
    assert np.array_equal(actual, img)


def test_gamma_correction_values():
    img = np.array([
        [[30, 80, 140], [220, 0, 255]]
    ], dtype=np.uint8)

    actual = enhancement.gamma_correction(img, gamma=0.7)
    assert actual.shape == img.shape
    assert actual.dtype == np.uint8
    assert actual[0, 0, 0] == 12
    assert actual[0, 0, 1] == 49
    assert actual[0, 0, 2] == 108
    assert actual[0, 1, 0] == 207


def test_gamma_correction_invalid_gamma():
    img = np.zeros((4, 4, 3), dtype=np.uint8)

    for bad_gamma in (0.0, -0.5, -1.0):
        with pytest.raises(ValueError):
            enhancement.gamma_correction(img, gamma=bad_gamma)


# =========================================================
# 2. CLAHE & Enhance Image Tests
# =========================================================

def test_clahe_luminance_shape_and_dtype():
    img = np.random.default_rng(42).integers(0, 256, size=(16, 16, 3), dtype=np.uint8)

    out = enhancement.clahe_luminance(img, clip_limit=2.0, tile_grid_size=(8, 8))
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_enhance_image_with_and_without_clahe():
    img = np.random.default_rng(42).integers(20, 220, size=(16, 16, 3), dtype=np.uint8)

    only_gamma = enhancement.enhance_image(img, gamma=0.7, use_clahe=False)
    expected_gamma = enhancement.gamma_correction(img, gamma=0.7)
    assert np.array_equal(only_gamma, expected_gamma)

    with_clahe = enhancement.enhance_image(
        img, gamma=0.7, use_clahe=True, clip_limit=2.0, tile_grid_size=(8, 8)
    )
    assert with_clahe.shape == img.shape
    assert with_clahe.dtype == np.uint8


# =========================================================
# 3. Other Intensity & Brightness Tests
# =========================================================

def test_hist_eq_luminance():
    img = np.random.default_rng(42).integers(30, 230, size=(16, 16, 3), dtype=np.uint8)
    out = enhancement.hist_eq_luminance(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_log_transform():
    img = np.array([[[0, 50, 255]]], dtype=np.uint8)
    out = enhancement.log_transform(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert out[0, 0, 0] == 0
    assert out[0, 0, 2] == 255


def test_image_negative():
    img = np.array([[[0, 100, 255]]], dtype=np.uint8)
    expected = np.array([[[255, 155, 0]]], dtype=np.uint8)
    assert np.array_equal(enhancement.image_negative(img), expected)


def test_adjust_brightness_clipping():
    img = np.array([[[10, 100, 240]]], dtype=np.uint8)

    darker = enhancement.adjust_brightness(img, beta=-50)
    assert np.array_equal(darker, np.array([[[0, 50, 190]]], dtype=np.uint8))

    brighter = enhancement.adjust_brightness(img, beta=50)
    assert np.array_equal(brighter, np.array([[[60, 150, 255]]], dtype=np.uint8))


def test_luma_stats():
    gray_val = 120
    img = np.full((8, 8, 3), gray_val, dtype=np.uint8)
    mean_val, std_val = enhancement.luma_stats(img)
    assert np.isclose(mean_val, float(gray_val))
    assert np.isclose(std_val, 0.0)
