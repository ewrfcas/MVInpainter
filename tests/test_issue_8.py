import glob as glob_mod
import json
import re
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_readme_line_continuations_have_no_trailing_space():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    offending_lines = []
    for lineno, line in enumerate(readme.splitlines(), start=1):
        if re.search(r"\\\s+$", line):
            offending_lines.append((lineno, line))
    assert offending_lines == [], (
        f"Trailing whitespace after backslash: {offending_lines}"
    )


def test_roma_models_imports_cnn_and_dinov2(monkeypatch):
    fake_torch = types.ModuleType("torch")
    fake_torch.dtype = object
    fake_torch.float16 = "float16"

    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Sequential = MagicMock(return_value="seq")
    fake_nn.ModuleDict = MagicMock(return_value="mod_dict")
    fake_nn.Conv2d = MagicMock(return_value="conv")
    fake_nn.BatchNorm2d = MagicMock(return_value="bn")
    fake_torch.nn = fake_nn

    class FakeMatcher:
        def __init__(self, *args, **kwargs):
            pass

        def to(self, device):
            return self

        def load_state_dict(self, weights):
            return None

    fake_matcher = types.ModuleType("roma.models.matcher")
    fake_matcher.__all__ = [
        "warnings",
        "torch",
        "nn",
        "ConvRefiner",
        "CosKernel",
        "GP",
        "Decoder",
        "RegressionMatcher",
    ]
    fake_matcher.warnings = MagicMock()
    fake_matcher.torch = fake_torch
    fake_matcher.nn = fake_nn
    fake_matcher.ConvRefiner = MagicMock()
    fake_matcher.CosKernel = MagicMock()
    fake_matcher.GP = MagicMock()
    fake_matcher.Decoder = MagicMock()
    fake_matcher.RegressionMatcher = FakeMatcher

    fake_encoders = types.ModuleType("roma.models.encoders")
    fake_cnn_and_dinov2 = MagicMock(name="CNNandDinov2")
    fake_encoders.CNNandDinov2 = fake_cnn_and_dinov2

    fake_transformer = types.ModuleType("roma.models.transformer")
    fake_transformer.Block = MagicMock()
    fake_transformer.TransformerDecoder = MagicMock()
    fake_transformer.MemEffAttention = MagicMock()

    fake_roma = types.ModuleType("roma")
    fake_roma.__path__ = []
    fake_roma_models_pkg = types.ModuleType("roma.models")
    fake_roma_models_pkg.__path__ = []
    fake_roma_zoo_pkg = types.ModuleType("roma.models.model_zoo")
    fake_roma_zoo_pkg.__path__ = []

    for name, mod in {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "roma": fake_roma,
        "roma.models": fake_roma_models_pkg,
        "roma.models.model_zoo": fake_roma_zoo_pkg,
        "roma.models.matcher": fake_matcher,
        "roma.models.encoders": fake_encoders,
        "roma.models.transformer": fake_transformer,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules.pop("roma.models.model_zoo.roma_models", None)

    module_ns = runpy.run_path(
        str(REPO_ROOT / "roma" / "models" / "model_zoo" / "roma_models.py"),
        run_name="roma.models.model_zoo.roma_models",
    )
    assert module_ns.get("CNNandDinov2") is fake_cnn_and_dinov2
    matcher = module_ns["roma_model"](
        resolution=(14, 14), upsample_preds=False, weights={}
    )
    assert isinstance(matcher, FakeMatcher)
    fake_cnn_and_dinov2.assert_called_once()


def test_mask_adaption_sorts_input_file_lists(monkeypatch, tmp_path):
    input_dir = tmp_path / "scene"
    (input_dir / "obj_bbox").mkdir(parents=True)
    bbox_payload = json.dumps(
        {
            "bottom": [[10, 20], [30, 20], [30, 40], [10, 40]],
            "top": [[10, 10], [30, 10], [30, 30], [10, 30]],
        }
    )
    bbox_json = input_dir / "obj_bbox" / "0000.json"
    bbox_json.write_text(bbox_payload, encoding="utf-8")
    (input_dir / "obj_bbox" / "0001.json").write_text(bbox_payload, encoding="utf-8")

    unsorted_files = {
        f"{input_dir}/removal/*": [
            f"{input_dir}/removal/0002.png",
            f"{input_dir}/removal/0000.png",
            f"{input_dir}/removal/0001.png",
        ],
        f"{input_dir}/obj_bbox/*.png": [
            f"{input_dir}/obj_bbox/0001.png",
            f"{input_dir}/obj_bbox/0000.png",
        ],
        f"{input_dir}/obj_bbox/*.json": [
            f"{input_dir}/obj_bbox/0001.json",
            f"{input_dir}/obj_bbox/0000.json",
        ],
        f"{input_dir}/plane_masks/*": [
            f"{input_dir}/plane_masks/0002.png",
            f"{input_dir}/plane_masks/0000.png",
            f"{input_dir}/plane_masks/0001.png",
        ],
    }

    monkeypatch.setattr(glob_mod, "glob", lambda pattern: list(unsorted_files[pattern]))

    matched_pairs = []
    read_masks = []
    read_images = []

    class FakeCertainty:
        shape = (8, 8)

        def clone(self):
            return np.ones((8, 8), dtype=np.float32)

    class FakeTensor:
        def __init__(self, arr):
            self._arr = arr

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class FakeRomaModel:
        def match(self, im_a, im_b, device=None):
            matched_pairs.append((Path(im_a).name, Path(im_b).name))
            return None, FakeCertainty()

        def sample(self, warp, certainty):
            return None, certainty

        def to_pixel_coordinates(self, matches, h1, w1, h2, w2):
            pts = np.array(
                [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
                dtype=np.float32,
            )
            return FakeTensor(pts), FakeTensor(pts)

    fake_roma = types.ModuleType("roma")
    fake_roma.roma_outdoor = lambda device="cuda": FakeRomaModel()

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.INTER_NEAREST = 0
    fake_cv2.RANSAC = 8

    def fake_imread(path):
        read_masks.append(Path(path).name)
        return np.zeros((16, 16, 3), dtype=np.uint8)

    fake_cv2.imread = fake_imread
    fake_cv2.resize = lambda img, size, interpolation=None: np.zeros(
        (size[1], size[0]) + img.shape[2:], dtype=img.dtype
    )
    fake_cv2.findHomography = lambda src, dst, method, thresh: (
        np.eye(3, dtype=np.float32),
        None,
    )
    fake_cv2.perspectiveTransform = lambda pts, M: pts
    fake_cv2.convexHull = lambda pts: np.array(
        [[[0, 0]], [[10, 0]], [[10, 10]], [[0, 10]]], dtype=np.int32
    )
    fake_cv2.circle = lambda *args, **kwargs: None
    fake_cv2.polylines = lambda *args, **kwargs: None
    fake_cv2.line = lambda *args, **kwargs: None
    fake_cv2.fillConvexPoly = lambda *args, **kwargs: None
    fake_cv2.dilate = lambda img, kernel, iterations=1: img
    fake_cv2.imwrite = lambda path, img: True

    class FakeNoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = lambda: FakeNoGrad()

    fake_utils = types.ModuleType("utils")
    fake_utils.__path__ = []
    fake_masking = types.ModuleType("utils.masking")
    fake_masking.random_irregular_object_mask = lambda mask, **kwargs: mask

    fake_plt = types.ModuleType("matplotlib.pyplot")

    def fake_plt_imread(path):
        read_images.append((Path(path).parent.name, Path(path).name))
        return np.zeros((16, 16, 3), dtype=np.float32)

    fake_plt.imread = fake_plt_imread
    fake_plt.imsave = lambda path, img: None

    fake_matplotlib = types.ModuleType("matplotlib")
    fake_matplotlib.__path__ = []
    fake_matplotlib.pyplot = fake_plt

    for name, mod in {
        "cv2": fake_cv2,
        "torch": fake_torch,
        "roma": fake_roma,
        "utils": fake_utils,
        "utils.masking": fake_masking,
        "matplotlib": fake_matplotlib,
        "matplotlib.pyplot": fake_plt,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(
        sys,
        "argv",
        ["mask_adaption.py", "--input_path", str(input_dir), "--h", "16", "--w", "16"],
    )
    runpy.run_path(str(REPO_ROOT / "mask_adaption.py"), run_name="__main__")

    assert matched_pairs == [("0000.png", "0001.png"), ("0001.png", "0002.png")]
    assert read_masks == ["0000.png", "0001.png"]
    assert read_images == [
        ("obj_bbox", "0000.png"),
        ("removal", "0001.png"),
        ("removal", "0002.png"),
    ]
