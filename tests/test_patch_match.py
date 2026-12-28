"""Unit tests of the Python API on small synthetic images."""

import ctypes
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

import patchmatch
from patchmatch import _lib, patch_match

HEIGHT, WIDTH = 48, 64
HOLE = (slice(20, 28), slice(24, 36))
AROUND_HOLE = (slice(14, 34), slice(18, 42))


def gradient(height: int, width: int) -> np.ndarray:
    """Smooth color gradient with a little noise, below white."""
    y, x = np.mgrid[0:height, 0:width]
    rgb = np.stack([4 * x, 5 * y, 2 * (x + y)], axis=-1) * 64 // max(height, width)
    noise = np.random.default_rng(0).integers(0, 8, rgb.shape)
    return np.clip(rgb + noise, 0, 200).astype(np.uint8)


@pytest.fixture
def image() -> np.ndarray:
    """Smooth color gradient with a little noise and a white rectangular hole."""
    img = gradient(HEIGHT, WIDTH)
    img[HOLE] = 255
    return img


@pytest.fixture
def regular_image() -> np.ndarray:
    """Noisy pattern that repeats every 8 pixels, as ijmap describes, with the hole.

    The regularity term copies from whole periods away, which in the gradient of
    ``image`` shifted the fill by up to 35 color values.
    """
    rng = np.random.default_rng(0)
    tile = rng.integers(80, 120, (8, 8, 3))
    noise = rng.integers(0, 8, (HEIGHT, WIDTH, 3))
    img = (np.tile(tile, (HEIGHT // 8, WIDTH // 8, 1)) + noise).astype(np.uint8)
    img[HOLE] = 255
    return img


@pytest.fixture
def hole_mask() -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    mask[HOLE] = 1
    return mask


@pytest.fixture
def ijmap() -> np.ndarray:
    """Regularity coordinates of a pattern that repeats every 8 pixels."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    ij = np.stack([y % 8 / 8, x % 8 / 8, np.zeros_like(y)], axis=-1)
    return ij.astype(np.float32)


@pytest.fixture(autouse=True)
def seed():
    patchmatch.set_random_seed(0)


def assert_filled(result: np.ndarray, source: np.ndarray) -> None:
    """The hole is filled to blend in, and all other pixels keep their values."""
    assert result.shape == source.shape
    assert result.dtype == np.uint8
    known = np.ones(source.shape[:2], dtype=bool)
    known[HOLE] = False
    np.testing.assert_array_equal(result[known], source[known])

    # the coarsest level starts with these colors, so only the tests of the textures and
    # patterns notice a fill that stays flat
    ring = np.zeros_like(known)
    ring[AROUND_HOLE] = True
    ring[HOLE] = False
    fill = result[HOLE].reshape(-1, 3).mean(axis=0)
    color_diff = np.abs(fill - source[ring].mean(axis=0))
    assert color_diff.max() < 10, color_diff


# --- package ----------------------------------------------------------------


def test_library_available():
    assert patchmatch.patchmatch_available


def test_top_level_exports():
    for name in patch_match.__all__:
        assert getattr(patchmatch, name) is getattr(patch_match, name)


def test_version():
    assert isinstance(patchmatch.__version__, str)
    assert patchmatch.__version__[0].isdigit()


# --- inpaint ----------------------------------------------------------------


def test_inpaint_default_mask_fills_white_pixels(image):
    assert_filled(patchmatch.inpaint(image, patch_size=3), image)


def test_inpaint_explicit_mask(image, hole_mask):
    image[HOLE] = 0  # not white: only the explicit mask marks the hole
    assert_filled(patchmatch.inpaint(image, hole_mask, patch_size=3), image)


def test_inpaint_global_mask(image, hole_mask):
    global_mask = np.zeros_like(hole_mask)
    global_mask[:8] = 1
    assert_filled(
        patchmatch.inpaint(image, global_mask=global_mask, patch_size=3), image
    )


@pytest.mark.parametrize("shape", [(0, 0, 3), (0, 10, 3), (10, 0, 3)])
def test_inpaint_empty_image(shape, ijmap):
    empty = np.zeros(shape, dtype=np.uint8)
    global_mask = np.zeros(shape[:2], dtype=np.uint8)
    results = [
        patchmatch.inpaint(empty, patch_size=3),
        patchmatch.inpaint(empty, global_mask=global_mask),
        patchmatch.inpaint_regularity(empty, None, ijmap, patch_size=3),
        patchmatch.inpaint_regularity(empty, None, ijmap, global_mask=global_mask),
    ]
    for result in results:
        assert result.shape == shape
        assert result is not empty


@pytest.mark.parametrize("covered", [False, True], ids=["no-hole", "global-mask"])
@pytest.mark.parametrize(
    "func",
    [patchmatch.inpaint, patchmatch.inpaint_regularity],
    ids=lambda f: f.__name__,
)
def test_input_without_holes_skips_the_native_code(
    monkeypatch, image, hole_mask, ijmap, func, covered
):
    """The result equals the input, but the native code ran every level.

    That took 14 s for a 512 x 512 image with the default patch size.
    """

    def native_call(*args):
        pytest.fail("the native code was called")

    monkeypatch.setattr(patch_match, "_call", native_call)
    mask = hole_mask if covered else np.zeros_like(hole_mask)
    kwargs = {"ijmap": ijmap} if func is patchmatch.inpaint_regularity else {}

    result = func(image, mask, global_mask=hole_mask if covered else None, **kwargs)

    np.testing.assert_array_equal(result, image)
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize("patch_size", [1, 3, 7])
def test_inpaint_patch_sizes(image, patch_size):
    assert_filled(patchmatch.inpaint(image, patch_size=patch_size), image)


def test_inpaint_thin_hole_takes_the_colors_beside_it():
    """A thin hole that runs from a color gradient into a plain region.

    The coarser levels do not have it, and its plain part was filled with the
    colors of the gradient in a third of the seeds.
    """
    plain = (150, 170, 90)
    y, x = np.mgrid[0:96, 0:48]
    gradient = np.stack([10 + 3 * x, 200 - 3 * x, np.full_like(x, 60)], axis=-1)
    noise = np.random.default_rng(0).integers(-3, 4, gradient.shape)
    image = (np.where(y[..., None] < 72, gradient, plain) + noise).astype(np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[48:, 22:26] = 1
    image[mask == 1] = 255

    for seed in range(20):
        patchmatch.set_random_seed(seed)
        result = patchmatch.inpaint(image, mask, patch_size=3)
        fill = result[76:, 22:26].reshape(-1, 3).mean(axis=0)
        assert np.abs(fill - plain).max() < 10, (seed, fill)


@pytest.mark.parametrize("transpose", [False, True], ids=["right", "bottom"])
@pytest.mark.parametrize("patch_size", [1, 3])
def test_inpaint_textures_the_image_border(patch_size, transpose):
    """Outpainting: the outermost line of a hole at the image border was flat.

    Up to patch_size 4 no patch that covered it got a weight above zero, so it kept
    the colors upsampled from the coarse levels (detail 0.06).
    """
    rng = np.random.default_rng(0)
    texture = rng.integers(-20, 21, (HEIGHT, WIDTH, 3)) + np.array([120, 140, 100])
    image = texture.astype(np.uint8)
    image[:, WIDTH // 2 :] = 255
    if transpose:
        image = image.transpose(1, 0, 2)

    result = patchmatch.inpaint(image, patch_size=patch_size).astype(float)

    if transpose:
        result = result.transpose(1, 0, 2)
    outermost = result[:, -1].std(axis=0).mean()
    known = result[:, : WIDTH // 2].reshape(-1, 3).std(axis=0).mean()
    assert outermost > 0.5 * known, outermost / known


def test_inpaint_continues_a_repeating_pattern():
    """A hole over the center of concentric rings that repeat every 64 pixels.

    The 7x7 patches of patch_size 3 were smaller than the hole on its coarsest
    level, so they filled it from several shifted copies (error 56 to 60).
    """
    palette = np.array([[230, 60, 90], [40, 70, 140], [250, 240, 190], [90, 200, 190]])
    y, x = np.mgrid[0:128, 0:128]
    rings = np.hypot(y % 64 - 32, x % 64 - 32) // 8
    image = palette[rings.astype(int) % 4].astype(np.uint8)
    mask = (np.hypot(y - 96, x - 96) < 20).astype(np.uint8)

    result = patchmatch.inpaint(image, mask, patch_size=3)

    error = np.abs(result.astype(int) - image)[mask == 1].mean()
    assert error < 5, error


def test_inpaint_little_known_area_is_not_black():
    """No patch of the default size fits into a strip of 16 pixels.

    Without a source on any level, 17 % of the fill stayed black.
    """
    image = gradient(64, 64) + 50
    mask = np.ones(image.shape[:2], dtype=np.uint8)
    mask[:, -16:] = 0

    fill = patchmatch.inpaint(image, mask)[mask == 1]

    assert fill.min() > 30, fill.min()


def test_inpaint_many_small_holes():
    """The peel stops searching the whole image for the first pixels of every hole.

    5000 specks in an image of 2048 x 2048 pixels took 37 s instead of 2 s in 2.2.
    """
    image = gradient(512, 512)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[4::8, 4::8] = 1
    source = image.copy()
    source[mask == 1] = 255

    result = patchmatch.inpaint(source, mask, patch_size=3)

    np.testing.assert_array_equal(result[mask == 0], image[mask == 0])
    assert np.abs(result.astype(int) - image)[mask == 1].max() < 20


@pytest.mark.parametrize("regularity", [False, True], ids=["inpaint", "regularity"])
@pytest.mark.parametrize("tall", [True, False], ids=["tall", "wide"])
def test_inpaint_very_large_image(tall, regularity):
    """Coordinate products overflowed a C int near the end of very large images.

    The regularity metric crashed from 46,342 pixels on, and the upsampling filled
    a hole near the bottom black from 65,537 pixels on.
    """
    image = np.random.default_rng(0).integers(90, 110, (70_000, 4, 3), dtype=np.uint8)
    image[-30:-20, 1:3] = 255
    if not tall:
        image = image.transpose(1, 0, 2)
    holes = (image == 255).all(axis=2)

    if regularity:
        ijmap = np.zeros(image.shape, dtype=np.float32)
        result = patchmatch.inpaint_regularity(image, None, ijmap, patch_size=1)
    else:
        result = patchmatch.inpaint(image, patch_size=1)

    np.testing.assert_array_equal(result[~holes], image[~holes])
    assert np.abs(result[holes].mean(axis=0) - 100).max() < 10


def test_inpaint_does_not_modify_inputs(image, hole_mask):
    global_mask = np.zeros_like(hole_mask)
    global_mask[:8] = 1  # beside the hole: one over it skips the native code
    before = [array.copy() for array in (image, hole_mask, global_mask)]
    patchmatch.inpaint(image, hole_mask, global_mask=global_mask, patch_size=3)
    for array, copy in zip((image, hole_mask, global_mask), before, strict=True):
        np.testing.assert_array_equal(array, copy)


def test_concurrent_inpaint_is_deterministic(image):
    # the native code runs without the GIL, so the threads really overlap
    expected = patchmatch.inpaint(image, patch_size=3)
    with ThreadPoolExecutor(4) as pool:
        results = list(
            pool.map(lambda _: patchmatch.inpaint(image, patch_size=3), range(16))
        )
    for result in results:
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("use_global_mask", [False, True], ids=["", "global"])
@pytest.mark.parametrize("regularity", [False, True], ids=["inpaint", "regularity"])
def test_seed_argument_equals_set_random_seed(
    image, hole_mask, ijmap, regularity, use_global_mask
):
    global_mask = None
    if use_global_mask:
        global_mask = np.zeros_like(hole_mask)
        global_mask[:8] = 1

    def fill(**seed):
        if regularity:
            return patchmatch.inpaint_regularity(
                image, hole_mask, ijmap, global_mask=global_mask, patch_size=3, **seed
            )
        return patchmatch.inpaint(
            image, hole_mask, global_mask=global_mask, patch_size=3, **seed
        )

    patchmatch.set_random_seed(5)
    expected = fill()
    patchmatch.set_random_seed(0)  # the global seed does not apply to this call
    np.testing.assert_array_equal(fill(seed=5), expected)
    np.testing.assert_array_equal(fill(seed=np.int64(5 + 2**32)), expected)
    assert not np.array_equal(fill(seed=0), expected)


def test_concurrent_seeds_are_deterministic(image):
    seeds = list(range(8))
    expected = [patchmatch.inpaint(image, patch_size=3, seed=s) for s in seeds]
    with ThreadPoolExecutor(4) as pool:
        results = list(
            pool.map(
                lambda s: patchmatch.inpaint(image, patch_size=3, seed=s), seeds * 2
            )
        )
    for result, seed in zip(results, seeds * 2, strict=True):
        np.testing.assert_array_equal(result, expected[seed])


@pytest.mark.parametrize("seed", [1.5, "1"])
def test_seed_must_be_an_integer(image, seed):
    with pytest.raises(TypeError, match="seed must be an integer"):
        patchmatch.inpaint(image, seed=seed)


@pytest.fixture
def default_threads():
    yield
    patchmatch.set_num_threads(0)


@pytest.mark.parametrize("patch_size", [3, 7])
@pytest.mark.parametrize("variant", ["plain", "global_mask", "regularity"])
def test_fill_does_not_depend_on_threads(ijmap, variant, patch_size, default_threads):
    # larger than image, so that every level has several rows of work for the threads
    img = gradient(128, 192)
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    mask[40:90, 60:150] = 1
    kwargs = {"patch_size": patch_size}
    if variant == "global_mask":
        kwargs["global_mask"] = np.zeros_like(mask)
        kwargs["global_mask"][:16] = 1

    def fill(threads):
        patchmatch.set_num_threads(threads)
        patchmatch.set_random_seed(0)
        if variant == "regularity":
            return patchmatch.inpaint_regularity(img, mask, ijmap, **kwargs)
        return patchmatch.inpaint(img, mask, **kwargs)

    # not the default: on one core (OPENCV_FOR_THREADS_NUM=1) it is one thread as well
    np.testing.assert_array_equal(fill(1), fill(4))


@pytest.mark.parametrize(
    ("threads", "error"),
    [(-1, ValueError), (2**31, ValueError), (1.5, TypeError), ("2", TypeError)],
)
def test_set_num_threads_rejects_invalid_values(threads, error):
    with pytest.raises(error, match="threads must be"):
        patchmatch.set_num_threads(threads)


@pytest.mark.parametrize("verbose", [True, False])
def test_set_verbose_prints_progress(verbose):
    # The native code writes to its own C runtime's stderr. On Windows the DLL
    # links the static runtime, whose stderr is not redirected by pytest's capfd,
    # so the output is checked in a separate process.
    code = (
        "import numpy as np, patchmatch\n"
        "img = np.full((32, 32, 3), 100, dtype=np.uint8)\n"
        "img[8:16, 8:16] = 255\n"
        f"patchmatch.set_verbose({verbose})\n"
        "patchmatch.inpaint(img, patch_size=3)\n"
    )
    process = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert ("Inpainting level" in process.stderr) is verbose


# --- inpaint_regularity -----------------------------------------------------


@pytest.mark.parametrize("use_mask", [False, True], ids=["white", "mask"])
@pytest.mark.parametrize("use_global_mask", [False, True], ids=["", "global"])
@pytest.mark.parametrize("guide_weight", [0.0, 0.25, 1.0])
def test_inpaint_regularity(
    regular_image, hole_mask, ijmap, use_mask, use_global_mask, guide_weight
):
    global_mask = np.zeros_like(hole_mask)
    global_mask[:8] = 1
    result = patchmatch.inpaint_regularity(
        regular_image,
        hole_mask if use_mask else None,
        ijmap,
        global_mask=global_mask if use_global_mask else None,
        patch_size=3,
        guide_weight=guide_weight,
    )
    assert_filled(result, regular_image)


def test_inpaint_regularity_without_weight_equals_inpaint(regular_image, ijmap):
    """With a weight of 0, the regularity term drops out of the distance."""
    np.testing.assert_array_equal(
        patchmatch.inpaint_regularity(
            regular_image, None, ijmap, patch_size=3, guide_weight=0
        ),
        patchmatch.inpaint(regular_image, patch_size=3),
    )


def test_inpaint_regularity_scales_smaller_ijmap(image):
    """The map is scaled to the image, see RegularityGuidedPatchDistanceMetricV2."""
    ijmap = np.zeros((HEIGHT // 2, WIDTH // 3, 3), dtype=np.float32)
    assert_filled(
        patchmatch.inpaint_regularity(image, None, ijmap, patch_size=3), image
    )


# --- input conversion and validation ----------------------------------------


def test_inpaint_accepts_pil_images(image, hole_mask):
    result = patchmatch.inpaint(
        Image.fromarray(image), Image.fromarray(hole_mask), patch_size=3
    )
    assert_filled(result, image)


def test_inpaint_accepts_non_contiguous_image(image):
    wide = np.repeat(image, 2, axis=1)[:, ::2]
    assert not wide.flags.c_contiguous
    assert_filled(patchmatch.inpaint(wide, patch_size=3), image)


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 1), dtype=np.uint8),
        np.zeros((10, 10), dtype=bool),
        Image.new("L", (10, 10)),
        Image.new("1", (10, 10)),
    ],
    ids=["2d", "3d", "bool", "pil-L", "pil-1"],
)
def test_canonize_mask_array(mask):
    result = patch_match._canonize_mask_array(mask)
    assert result.shape == (10, 10, 1)
    assert result.dtype == np.uint8
    assert result.flags.c_contiguous


def test_palette_mask_uses_its_colors(hole_mask):
    """The indices of a palette image marked everything but the hole: white was 0."""
    mask = Image.fromarray(hole_mask * 255).convert("RGB").quantize(2)
    assert np.asarray(mask)[HOLE].max() == 0

    holes = patch_match._canonize_mask_array(mask)[..., 0] != 0

    np.testing.assert_array_equal(holes, hole_mask != 0)


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((10, 10, 3), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
        np.zeros(10, dtype=np.uint8),
    ],
    ids=["3-channel", "float", "1d"],
)
def test_canonize_mask_array_invalid(mask):
    with pytest.raises(ValueError, match="mask"):
        patch_match._canonize_mask_array(mask)


@pytest.mark.parametrize(
    "bad_image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
    ],
    ids=["gray", "rgba", "float"],
)
def test_inpaint_invalid_image(bad_image):
    with pytest.raises(ValueError, match="image"):
        patchmatch.inpaint(bad_image)


@pytest.mark.parametrize("argument", ["mask", "global_mask"])
@pytest.mark.parametrize(
    "func",
    [patchmatch.inpaint, patchmatch.inpaint_regularity],
    ids=lambda f: f.__name__,
)
def test_mask_size_must_match_image(image, ijmap, func, argument):
    kwargs = {"mask": None, argument: np.zeros((HEIGHT // 2, WIDTH), dtype=np.uint8)}
    if func is patchmatch.inpaint_regularity:
        kwargs["ijmap"] = ijmap
    with pytest.raises(ValueError, match=f"{argument} must have the same height"):
        func(image, **kwargs)


# 2**31 wrapped to a negative C int, which never terminated
@pytest.mark.parametrize("patch_size", [0, -1, 2**30, 2**31])
@pytest.mark.parametrize(
    "func",
    [patchmatch.inpaint, patchmatch.inpaint_regularity],
    ids=lambda f: f.__name__,
)
def test_invalid_patch_size(image, ijmap, func, patch_size):
    kwargs = {"ijmap": ijmap} if func is patchmatch.inpaint_regularity else {}
    with pytest.raises(ValueError, match="patch_size"):
        func(image, None, patch_size=patch_size, **kwargs)


@pytest.mark.parametrize("patch_size", [3.0, "3", None])
def test_patch_size_must_be_an_integer(image, patch_size):
    with pytest.raises(TypeError, match="patch_size must be an integer"):
        patchmatch.inpaint(image, patch_size=patch_size)


def test_patch_size_accepts_numpy_integers(image):
    expected = patchmatch.inpaint(image, patch_size=3)
    np.testing.assert_array_equal(
        patchmatch.inpaint(image, patch_size=np.int64(3)), expected
    )


@pytest.mark.parametrize(
    "bad_ijmap",
    [
        np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64),
        np.zeros((HEIGHT, WIDTH, 2), dtype=np.float32),
        np.zeros((0, WIDTH, 3), dtype=np.float32),
        [[[0.0, 0.0, 0.0]]],
        np.full((HEIGHT, WIDTH, 3), np.nan, dtype=np.float32),
        np.full((HEIGHT, WIDTH, 3), np.inf, dtype=np.float32),
    ],
    ids=["float64", "2-channel", "empty", "list", "nan", "inf"],
)
def test_inpaint_regularity_invalid_ijmap(image, bad_ijmap):
    with pytest.raises(ValueError, match="ijmap"):
        patchmatch.inpaint_regularity(image, None, bad_ijmap)


@pytest.mark.parametrize("guide_weight", [-1.0, -0.5, float("nan"), float("inf"), 1e39])
def test_inpaint_regularity_invalid_guide_weight(image, ijmap, guide_weight):
    # a weight of -1 used to crash the native code, other negative weights made it
    # read outside of the similarity table, and 1e39 became infinity as a C float
    with pytest.raises(ValueError, match="guide_weight"):
        patchmatch.inpaint_regularity(image, None, ijmap, guide_weight=guide_weight)


# --- native errors ----------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "PM_inpaint",
        "PM_inpaint2",
        "PM_inpaint_regularity",
        "PM_inpaint2_regularity",
        "PM_inpaint_seeded",
    ],
)
def test_native_exception_raises_runtime_error(name):
    # A null data pointer with a non-empty shape fails an OpenCV assertion. The
    # exception must not propagate through the C interface and abort the process.
    func = getattr(patch_match._get_lib(), name)
    bad = _lib.CMatT(None, _lib.CShapeT(4, 4, 3), 0)
    args = [
        bad
        if argtype is _lib.CMatT
        else ctypes.pointer(bad)
        if argtype is ctypes.POINTER(_lib.CMatT)
        else argtype(3)
        for argtype in func.argtypes
    ]
    with pytest.raises(RuntimeError, match=r"patchmatch failed: .*Assertion failed"):
        patch_match._call(func, *args)


def test_native_rejects_negative_guide_weight(image, hole_mask, ijmap):
    """The C++ metric checks the weight as well, for callers that bypass Python."""
    lib = patch_match._get_lib()
    mask = hole_mask[..., np.newaxis]
    args = (image, mask, ijmap, ctypes.c_int(3), ctypes.c_float(-1))
    with pytest.raises(RuntimeError, match="guide weight must be >= 0"):
        patch_match._call(lib.PM_inpaint_regularity, *args)


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("image", np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)),
        ("image", np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)),
        ("mask", np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)),
        ("mask", np.zeros((HEIGHT // 2, WIDTH, 1), dtype=np.uint8)),
        ("global_mask", np.zeros((HEIGHT, WIDTH, 1), dtype=np.float32)),
        ("global_mask", np.zeros((HEIGHT, WIDTH // 2, 1), dtype=np.uint8)),
        ("ijmap", np.zeros((0, WIDTH, 3), dtype=np.float32)),
        ("ijmap", np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)),
        ("ijmap", np.zeros((HEIGHT, WIDTH, 1), dtype=np.float32)),
        ("ijmap", np.zeros((HEIGHT, WIDTH, 0), dtype=np.float32)),
        ("patch_size", ctypes.c_int(0)),
        ("patch_size", ctypes.c_int(2**30)),
    ],
    ids=[
        "image-float",
        "image-rgba",
        "mask-3-channel",
        "mask-size",
        "global-mask-float",
        "global-mask-size",
        "ijmap-empty",
        "ijmap-uint8",
        "ijmap-1-channel",
        "ijmap-0-channel",
        "patch-size-0",
        "patch-size-2**30",
    ],
)
def test_native_rejects_invalid_inputs(image, hole_mask, ijmap, argument, value):
    """The C++ code checks what it indexes, for callers that bypass Python."""
    args = {
        "image": image,
        "mask": hole_mask[..., np.newaxis],
        "global_mask": np.zeros_like(hole_mask)[..., np.newaxis],
        "ijmap": ijmap,
        "patch_size": ctypes.c_int(3),
        "guide_weight": ctypes.c_float(0.25),
    }
    args[argument] = value
    func = patch_match._get_lib().PM_inpaint2_regularity
    values = list(args.values())
    with pytest.raises(RuntimeError, match="Assertion failed"):
        patch_match._call(func, *values)


@pytest.mark.parametrize("threads", [0, 1])
def test_native_accepts_empty_image(threads, default_threads):
    # Python returns empty images before the native call; C callers still get an
    # empty result instead of a failure. OpenCV 4.6 returns it with shape (0, 0, 1).
    patchmatch.set_num_threads(threads)
    lib = patch_match._get_lib()
    empty = np.zeros((0, 10, 3), dtype=np.uint8)
    mask = np.zeros((0, 10, 1), dtype=np.uint8)
    assert patch_match._call(lib.PM_inpaint, empty, mask, ctypes.c_int(3)).size == 0


def test_native_rejects_unsupported_dtype(image, hole_mask):
    lib = patch_match._get_lib()
    source = _lib.np_to_pymat(image)
    source.dtype = len(_lib._PYMAT_DTYPES)
    args = (source, hole_mask[..., np.newaxis], ctypes.c_int(3))
    with pytest.raises(RuntimeError, match="unsupported dtype"):
        patch_match._call(lib.PM_inpaint, *args)


# --- missing native library -------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda img: patchmatch.set_random_seed(0),
        lambda img: patchmatch.set_verbose(False),
        lambda img: patchmatch.set_num_threads(0),
        lambda img: patchmatch.inpaint(img),
        lambda img: patchmatch.inpaint_regularity(
            img, None, np.zeros(img.shape, dtype=np.float32)
        ),
    ],
    ids=[
        "set_random_seed",
        "set_verbose",
        "set_num_threads",
        "inpaint",
        "inpaint_regularity",
    ],
)
def test_unavailable_library_raises(monkeypatch, image, call):
    monkeypatch.setattr(patch_match, "_lib", None)
    with pytest.raises(RuntimeError, match="not available"):
        call(image)


def test_find_library_reports_missing_file(monkeypatch):
    monkeypatch.setattr(_lib, "LIBRARY_NAME", "does-not-exist.so")
    with pytest.raises(OSError, match=r"does-not-exist\.so not found"):
        _lib.find_library()


def test_import_without_native_library():
    """A failed build from the sdist installs the package without the library.

    The import has to work and explain how to fix it, see the overrides in
    pyproject.toml. The module is reloaded in a separate process, so the other
    tests keep the loaded library.
    """
    code = (
        "import importlib\n"
        "from patchmatch import _lib, patch_match\n"
        "_lib.LIBRARY_NAME = 'missing-library'\n"
        "importlib.reload(patch_match)\n"
        "assert not patch_match.patchmatch_available\n"
    )
    process = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "missing-library not found" in process.stderr
    assert "--no-cache-dir" in process.stderr


def test_import_with_incompatible_library():
    """A library without the PM_* functions must not break the import either.

    1.x compiled the library into the package directory, and pip keeps it there.
    Pillow's extension module stands in for it.
    """
    code = (
        "import importlib\n"
        "from pathlib import Path\n"
        "import PIL._imaging\n"
        "from patchmatch import _lib, patch_match\n"
        "_lib.find_library = lambda: Path(PIL._imaging.__file__)\n"
        "importlib.reload(patch_match)\n"
        "assert not patch_match.patchmatch_available\n"
    )
    process = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "patchmatch failed to load" in process.stderr
    assert "PM_" in process.stderr


# --- ctypes conversion ------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_pymat_roundtrip(dtype):
    npmat = (np.arange(10 * 20 * 3) % 100).astype(dtype).reshape(10, 20, 3)
    pymat = _lib.np_to_pymat(npmat)
    assert (pymat.shape.height, pymat.shape.width, pymat.shape.channels) == (10, 20, 3)

    result = _lib.pymat_to_np(pymat)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, npmat)
    assert not np.shares_memory(result, npmat)


def test_np_to_pymat_does_not_copy():
    npmat = np.zeros((2, 3, 1), dtype=np.uint8)
    pymat = _lib.np_to_pymat(npmat)
    assert pymat.data_ptr == npmat.ctypes.data


def test_np_to_pymat_unsupported_dtype():
    with pytest.raises(TypeError, match="int64"):
        _lib.np_to_pymat(np.zeros((2, 2, 1), dtype=np.int64))


def test_np_to_pymat_wrong_ndim():
    with pytest.raises(ValueError, match="3-dimensional"):
        _lib.np_to_pymat(np.zeros((2, 2), dtype=np.uint8))


def test_np_to_pymat_non_contiguous():
    with pytest.raises(ValueError, match="contiguous"):
        _lib.np_to_pymat(np.zeros((10, 10, 3), dtype=np.uint8)[::2])


def test_ctypes_structures_backwards_compatible():
    """CMatT/CShapeT stay importable from patch_match with the C layout."""
    assert patch_match.CMatT is _lib.CMatT
    assert patch_match.CShapeT is _lib.CShapeT
    assert ctypes.sizeof(_lib.CShapeT) == 3 * ctypes.sizeof(ctypes.c_int)
