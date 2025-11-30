import json
import os
import pathlib
from functools import partial

import cv2
import pycocotools.mask as mask_utils
import torch
from sam3 import build_sam3_image_model
from sam3.agent.client_llm import send_generate_request as send_generate_request_orig
from sam3.agent.client_sam3 import call_sam_service as call_sam_service_orig
from sam3.agent.inference import run_single_image_inference
from sam3.model.sam3_image_processor import Sam3Processor

# turn on tfloat32 for Ampere GPUs
# https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

LLM_CONFIGS = {
    # vLLM-served models
    "qwen3_vl_8b_thinking": {
        "provider": "vllm",
        "model": "Qwen/Qwen3-VL-8B-Thinking-FP8",
    },
    # models served via external APIs
    # add your own
}

model = "qwen3_vl_8b_thinking"
LLM_API_KEY = "DUMMY_API_KEY"

llm_config = LLM_CONFIGS[model]
llm_config["api_key"] = LLM_API_KEY
llm_config["name"] = model

# setup API endpoint
if llm_config["provider"] == "vllm":
    LLM_SERVER_URL = "http://localhost:8001/v1"  # replace this with your vLLM server address as needed
else:
    LLM_SERVER_URL = llm_config["base_url"]


# use bfloat16 for the entire notebook. If your card doesn't support it, try float16 instead
@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def main():
    processor = Sam3Processor(build_sam3_image_model(), confidence_threshold=0.5)
    image = "foreground_seg_examples/example2-flowers.jpg"
    prompt = "all foreground objects"
    image = os.path.abspath(image)
    send_generate_request = partial(
        send_generate_request_orig,
        server_url=LLM_SERVER_URL,
        model=llm_config["model"],
        api_key=llm_config["api_key"],
    )
    call_sam_service = partial(call_sam_service_orig, sam3_processor=processor)
    output_image_path = run_single_image_inference(
        image,
        prompt,
        llm_config,
        send_generate_request,
        call_sam_service,
        debug=True,
        output_dir="agent_output",
    )

    print(f"Output image saved at: {output_image_path}")
    json_path = pathlib.Path(output_image_path).with_suffix(".json")

    with open(json_path, "r") as f:
        segmentation_data = json.load(f)
    pred_masks = segmentation_data["pred_masks"]
    orig_h = int(segmentation_data["orig_img_h"])
    orig_w = int(segmentation_data["orig_img_w"])

    masks = []
    for pred_mask in pred_masks:
        rle_i = {"size": (orig_h, orig_w), "counts": pred_mask}
        bin_i = mask_utils.decode(rle_i)
        masks.append(bin_i)

    # combine all masks into one binary mask
    combined_mask = sum(masks)
    combined_mask = (combined_mask > 0).astype("uint8") * 255
    cv2.imwrite(
        str(
            pathlib.Path("foreground_seg_examples_outputs")
            / (pathlib.Path(output_image_path).stem + ".mask.png")
        ),
        combined_mask,
    )

    # get masked area as foreground, with black background
    orig_image = cv2.imread(image)
    orig_image[combined_mask == 0] = 0
    cv2.imwrite(
        str(
            pathlib.Path("foreground_seg_examples_outputs")
            / (pathlib.Path(output_image_path).stem + ".foreground.png")
        ),
        orig_image,
    )
    # get unmasked area as background, with black foreground
    orig_image = cv2.imread(image)
    orig_image[combined_mask != 0] = 0
    cv2.imwrite(
        str(
            pathlib.Path("foreground_seg_examples_outputs")
            / (pathlib.Path(output_image_path).stem + ".background.png")
        ),
        orig_image,
    )


if __name__ == "__main__":
    main()
