"""D435i calibration and viewport settings for the native Kit scene."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


TRANSLATE = "xformOp:translate"
ROTATE = "xformOp:rotateXYZ"
MOUNT_FIELDS = ("translation_m", "rotation_xyz_deg")


def _atomic_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            pending = Path(output.name)
            output.write(content)
        os.replace(pending, path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


class MountCalibration:
    def __init__(self, prim, path):
        from pxr import Gf

        self.path = path
        self._mount_path = prim.GetPath()
        self._translate = prim.GetAttribute(TRANSLATE)
        self._rotate = prim.GetAttribute(ROTATE)
        self._vector_types = (Gf.Vec3d, Gf.Vec3f)
        self.default = self.read()
        self.loaded = self.path.exists()
        if self.loaded:
            self.apply(json.loads(self.path.read_text(encoding="utf-8")))

    def read(self):
        values = (self._translate.Get(), self._rotate.Get())
        if any(value is None for value in values):
            raise ValueError(f"{self._mount_path} requires authored {TRANSLATE} and {ROTATE} values")
        return dict(zip(MOUNT_FIELDS, (list(value) for value in values), strict=True))

    def apply(self, values):
        vectors = [np.asarray(values[field], dtype=float) for field in MOUNT_FIELDS]
        if any(vector.shape != (3,) or not np.isfinite(vector).all() for vector in vectors):
            raise ValueError("Camera calibration translation and rotation must be finite XYZ triples")
        for attribute, vector_type, vector in zip(
            (self._translate, self._rotate), self._vector_types, vectors, strict=True,
        ):
            if not attribute.Set(vector_type(*vector)):
                raise RuntimeError(f"Could not set {attribute.GetPath()}")

    def save(self, path=None):
        _atomic_text(path or self.path, json.dumps(self.read(), indent=2, allow_nan=False) + "\n")


def _configure_head_viewport(api, settings):
    from pxr import UsdRender

    api.fill_frame = False
    api.resolution_scale = 1.0
    api.resolution = tuple(settings.GetResolutionAttr().Get())
    # Kit renders each viewport through its own product in the session layer.
    product = UsdRender.Product.Get(settings.GetPrim().GetStage(), api.render_product_path)
    if not product:
        raise RuntimeError(f"Missing viewport render product at {api.render_product_path}")
    product.CreatePixelAspectRatioAttr().Set(settings.GetPixelAspectRatioAttr().Get())
    product.CreateAspectRatioConformPolicyAttr().Set(settings.GetAspectRatioConformPolicyAttr().Get())
