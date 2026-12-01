
from rest_framework import serializers
from backend.plugin_manager import PluginManager

# fixed on the server: loading weights unpickles them, so a client never chooses the file
CHECKPOINT = "/models/sam3/sam3.pt"
MAX_PROMPTS = 5
MAX_PROMPT_LENGTH = 80
# the whole video is one SAM3 session: RAM grows with the frames, GPU memory with frames x objects
MAX_FRAMES = 300


class Sam3ParamsSerializer(serializers.Serializer):
    # comma-separated in the request, a list for the plugin
    prompts = serializers.CharField(default="person", max_length=(MAX_PROMPT_LENGTH + 2) * MAX_PROMPTS)
    score_threshold = serializers.FloatField(default=0.5, min_value=0.0, max_value=1.0)
    new_object_threshold = serializers.FloatField(default=0.7, min_value=0.0, max_value=1.0)
    nms_threshold = serializers.FloatField(default=0.1, min_value=0.0, max_value=1.0)
    include_masks = serializers.BooleanField(default=True)

    def validate_prompts(self, value: str):
        prompts = list(dict.fromkeys(p.strip() for p in value.split(",") if p.strip()))
        if not 1 <= len(prompts) <= MAX_PROMPTS:
            raise serializers.ValidationError(f"Between 1 and {MAX_PROMPTS} prompts are allowed.")
        if any(len(p) > MAX_PROMPT_LENGTH for p in prompts):
            raise serializers.ValidationError(f"A prompt has at most {MAX_PROMPT_LENGTH} characters.")
        return prompts

@PluginManager.export_serializer("sam3_pcs")
class Sam3PCSSerializer(serializers.Serializer):
    # one dict: the analyser client only sends bool, int, float, str and dict parameters
    sam3_params = serializers.DictField(required=False, default=dict)

    def validate_sam3_params(self, value):
        serializer = Sam3ParamsSerializer(data=value)
        serializer.is_valid(raise_exception=True)
        return {**serializer.validated_data, "checkpoint": CHECKPOINT, "max_frames": MAX_FRAMES}
