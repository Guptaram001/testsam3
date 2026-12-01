import json
import os
import tempfile
from typing import Any, Dict, List


class CocoWriter:
    """Streams annotations to a temporary file, then assembles one COCO JSON. Image and category ids start at 1."""

    def __init__(self, categories: List[str], fps: float, include_masks: bool = True):
        self.categories, self.fps, self.include_masks = categories, fps, include_masks
        self.images: List[Dict[str, Any]] = []
        self.n_annotations = 0
        self._tracks = set()
        fd, self._path = tempfile.mkstemp(suffix=".jsonl")
        self._file = os.fdopen(fd, "w", encoding="utf-8")

    def add_image(self, frame_index: int, time_ms: int, height: int, width: int) -> None:
        self.images.append({
            "id": frame_index + 1, "video_id": 1, "frame_index": frame_index, "time_ms": time_ms,
            "file_name": f"{frame_index:06d}.jpg", "width": width, "height": height,
        })

    def add(self, frame_index: int, category_id: int, track_id: int, rle: Dict[str, Any], score: float) -> None:
        from pycocotools import mask as mask_utils

        self.n_annotations += 1
        self._tracks.add(track_id)
        segmentation = []
        if self.include_masks:
            segmentation = {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}
        self._file.write(json.dumps({
            "id": self.n_annotations, "image_id": frame_index + 1, "category_id": category_id, "track_id": track_id,
            "bbox": [float(v) for v in mask_utils.toBbox(rle)], "area": int(mask_utils.area(rle)),
            "segmentation": segmentation, "iscrowd": 0, "score": float(score),
        }) + "\n")

    def summary(self) -> Dict[str, Any]:
        return {
            "fps": self.fps, "images": len(self.images), "annotations": self.n_annotations,
            "tracks": len(self._tracks), "categories": list(self.categories), "include_masks": self.include_masks,
        }

    def write(self, out) -> None:
        """Write the COCO JSON to the binary file ``out``."""
        self._file.flush()
        size = {k: self.images[0][k] for k in ("width", "height")} if self.images else {}
        head = {
            "info": {"description": "SportVid SAM3 PCS", "version": "1.0", "fps": self.fps},
            "licenses": [],
            "videos": [{"id": 1, **size}],
            "categories": [{"id": i, "name": name, "supercategory": "object"}
                           for i, name in enumerate(self.categories, start=1)],
            "images": self.images,
        }
        out.write(json.dumps(head)[:-1].encode("utf-8") + b', "annotations": [')
        with open(self._path, "rb") as lines:
            for i, line in enumerate(lines):
                out.write((b"," if i else b"") + line.rstrip(b"\n"))
        out.write(b"]}")

    def close(self) -> None:
        self._file.close()
        if os.path.exists(self._path):
            os.remove(self._path)