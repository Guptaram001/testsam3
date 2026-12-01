from dataclasses import dataclass, field
from typing import Any, Dict, Iterator

from ..manager import DataManager
from ..data import Data
from interface import analyser_pb2

COCO_FILE = "coco.json"


@DataManager.export("CocoData", analyser_pb2.COCO_DATA)
@dataclass(kw_only=True)
class CocoData(Data):
    """ A COCO JSON file. Only the summary is loaded; the file can be several GB and is read with iter_json(). """

    type: str = field(default="CocoData")
    summary: Dict[str, Any] = field(default_factory=dict)

    def load(self) -> None:
        super().load()
        assert self.check_fs(), "No filesystem handler installed"
        self.summary = self.load_dict("coco_data.yml").get("summary") or {}

    def save(self) -> None:
        super().save()
        assert self.check_fs(), "No filesystem handler installed"
        self.save_dict("coco_data.yml", {"summary": self.summary})

    def open_json(self, mode: str = "r"):
        assert self.check_fs(), "No filesystem handler installed"
        return self.fs.open_file(COCO_FILE, mode)

    def iter_json(self, chunk_size: int = 1 << 20) -> Iterator[bytes]:
        # not open_json(): reading through the fs handler loads the whole file into memory
        assert self.check_fs(), "No filesystem handler installed"
        with self.fs.zipfile.open(COCO_FILE) as f:
            while chunk := f.read(chunk_size):
                yield chunk

    def to_dict(self) -> dict:
        # cached as JSON and sent to the browser, so without the annotations
        return {**super().to_dict(), "summary": self.summary}