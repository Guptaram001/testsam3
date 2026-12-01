import logging
from typing import Dict

from backend.models import (
    PluginRun,
    PluginRunResult,
    Video
)
from backend.plugin_manager import PluginManager
from ..utils.analyser_client import TaskAnalyserClient
from data import DataManager
from backend.utils.task import Task, TaskFailure
from django.db import transaction
from django.conf import settings


@PluginManager.export_plugin("sam3_pcs")
class Sam3PCS(Task):
    ray_plugins = ("sam3_pcs",)

    def __init__(self):
        self.config = {
            "output_path": "/predictions/",
            "analyser_host": settings.GRPC_HOST,
            "analyser_port": settings.GRPC_PORT,
        }

    def __call__(
        self,
        parameters: Dict,
        video: Video = None,
        plugin_run: PluginRun = None,
        dry_run: bool = False,
        **kwargs
    ):
        max_frames = parameters["sam3_params"]["max_frames"]
        frames = int((video.duration or 0) / 1000 * (video.fps or 0))

        if frames > max_frames:
            raise TaskFailure(
                "sam3_video_too_long",
                f"The video has about {frames} frames; SAM3 segmentation takes at most {max_frames}",
                frames=frames, max_frames=max_frames,
            )
            
        manager = DataManager(self.config["output_path"])
        client = TaskAnalyserClient(
            host=self.config["analyser_host"],
            port=self.config["analyser_port"],
            plugin_run_db=plugin_run,
            manager=manager,
        )
        video_id = self.upload_video(client, video)
        if plugin_run is not None:
            plugin_run.progress = 0.05
            plugin_run.save()

        result = self.run_analyser(
            client,
            "sam3_pcs",
            parameters={"sam3_params": parameters["sam3_params"]},
            inputs={"video": video_id},
            outputs=["coco"],
            downloads=["coco"],
            plugin_run=plugin_run,
            progress_range=(0.05, 0.95),
        )
        if result is None or result[1].get("coco") is None:
            raise TaskFailure("sam3_failed", "The SAM3 segmentation did not return a result; see the Ray logs")
        coco = result[1]["coco"]

        if dry_run or plugin_run is None:
            logging.warning("dry_run or plugin_run is None")
            return {}

        with transaction.atomic():
            plugin_run_result_db = PluginRunResult.objects.create(
                plugin_run=plugin_run,
                data_id=coco.id,
                name="coco",
                type=PluginRunResult.TYPE_COCO,
            )
        return {
            "plugin_run": plugin_run.id.hex,
            "plugin_run_results": [plugin_run_result_db.id.hex],
            "data": {"coco": coco.id},
        }