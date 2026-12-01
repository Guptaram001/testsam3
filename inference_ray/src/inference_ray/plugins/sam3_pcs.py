import logging
import threading
from typing import Callable, Dict

from data import CocoData, Data, DataManager, VideoData
from inference_ray.plugin import AnalyserPlugin, AnalyserPluginManager
from utils import VideoDecoder


default_config = {
    "data_dir": "/data/",
    "host": "localhost",
    "port": 6379,
}

requires = {
    "video": VideoData,
}

provides = {
    "coco": CocoData,
}


@AnalyserPluginManager.export("sam3_pcs")
class Sam3PCS(
    AnalyserPlugin,
    config=default_config,
    parameters={},
    version="0.1",
    requires=requires,
    provides=provides,
):

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        self._lock = threading.Lock()
        self._runner = None

    def call(
        self,
        inputs: Dict[str, Data],
        data_manager: DataManager,
        parameters: Dict = None,
        callbacks: Callable = None,
    ):
        from PIL import Image
        from .sam3_video.coco_writer import CocoWriter
        from .sam3_video.runner import Sam3VideoRunner

        params = parameters["sam3_params"]
        prompts, max_frames = params["prompts"], params["max_frames"]

        # one run at a time: the model holds the thresholds and the GPU memory
        with self._lock, inputs["video"] as video:
            if self._runner is None:
                self._runner = Sam3VideoRunner(params["checkpoint"])
            runner = self._runner
            runner.configure(params)

            # 1) every frame of the video, at its own frame rate
            images, times = [], []
            with video.open_video() as f_video:
                decoder = VideoDecoder(f_video, extension=f".{video.ext}", ref_id=video.id)
                fps = decoder.fps()
                for frame in decoder:
                    if len(images) == max_frames:
                        raise ValueError(f"sam3_pcs: the video has more than {max_frames} frames.")
                    images.append(Image.fromarray(frame["frame"]))
                    times.append(frame["time"])
            if not images:
                raise RuntimeError("sam3_pcs: the video has no frames.")

            writer = CocoWriter(prompts, fps, params["include_masks"])
            try:
                width, height = images[0].size
                for index, time_ms in enumerate(times):
                    writer.add_image(index, time_ms, height, width)

                # 2) one session over the whole video; each prompt is one pass
                total, done, next_track = len(times) * len(prompts), 0, 1
                session = runner.open(images)
                images.clear()  # the session has its own copy
                try:
                    for category, prompt in enumerate(prompts, start=1):
                        # SAM3 numbers the objects of every prompt from 0; COCO track ids are unique in the file
                        track_ids = {}
                        for index, objects in runner.segment(session, prompt):
                            for obj_id, obj in objects.items():
                                if obj_id not in track_ids:
                                    track_ids[obj_id], next_track = next_track, next_track + 1
                                writer.add(index, category, track_ids[obj_id], obj["rle"], obj["score"])
                            done += 1
                            self.update_callbacks(callbacks, progress=done / total * 0.95)
                finally:
                    runner.close(session)

                logging.info(f"sam3_pcs: {writer.summary()}")
                with data_manager.create_data("CocoData") as output_data:
                    output_data.summary = writer.summary()
                    with output_data.open_json("w") as out:
                        writer.write(out)
            finally:
                writer.close()

        self.update_callbacks(callbacks, progress=1.0)
        return {"coco": output_data}