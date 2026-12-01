from typing import Any, Dict, Iterator, Tuple

import numpy as np

from utils.model_paths import checked_model_path


class Sam3VideoRunner:
    """The SAM3 video predictor (facebookresearch/sam3). Loaded once per replica."""

    def __init__(self, checkpoint: str):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("sam3_pcs needs a CUDA GPU.")
        from sam3.model.sam3_video_predictor import Sam3VideoPredictor

        self.predictor = Sam3VideoPredictor(checkpoint_path=checked_model_path(checkpoint))

    def configure(self, params: Dict[str, Any]) -> None:
        # the base SAM3 model ignores output_prob_thresh of a request; these attributes are what it reads
        model = self.predictor.model
        model.score_threshold_detection = params["score_threshold"]
        model.new_det_thresh = params["new_object_threshold"]
        model.det_nms_thresh = params["nms_threshold"]

    def open(self, images: list) -> str:
        """Start a session over all frames (RGB PIL images)."""
        return self.predictor.handle_request({
            "type": "start_session",
            "resource_path": images,
            "offload_video_to_cpu": True,
        })["session_id"]

    def close(self, session_id: str) -> None:
        self.predictor.handle_request({"type": "close_session", "session_id": session_id})

    def segment(self, session_id: str, prompt: str) -> Iterator[Tuple[int, Dict[int, Dict[str, Any]]]]:
        """(frame index in the chunk, {object id: {"rle", "score"}}) for every frame, in order."""
        import torch
        from pycocotools import mask as mask_utils

        # autocast is per thread, and Ray runs every call in a thread of its executor
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # a text prompt resets the session, so one session serves all prompts of a chunk
            self.predictor.handle_request(
                {"type": "add_prompt", "session_id": session_id, "frame_index": 0, "text": prompt})
            for result in self.predictor.handle_stream_request({
                "type": "propagate_in_video", "session_id": session_id, "propagation_direction": "forward",
                "start_frame_index": 0, "evict_cached_frame_outputs": True,
            }):
                out = result["outputs"]
                objects = {}
                for obj_id, score, mask in zip(out["out_obj_ids"], out["out_probs"], out["out_binary_masks"]):
                    if mask.any():  # empty after the overlap between objects was resolved
                        rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
                        objects[int(obj_id)] = {"rle": rle, "score": float(score)}
                yield int(result["frame_index"]), objects