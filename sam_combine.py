import abc
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model
from scipy.ndimage import binary_dilation

items = [
    "snack",
    "drink",
]
model = build_sam3_image_model()
processor = Sam3Processor(model)


class TestTimeAugmentation(abc.ABC):
    @abc.abstractmethod
    def augment(self, image: Image.Image) -> Image.Image:
        pass

    @abc.abstractmethod
    def deaugment_masks(self, masks: torch.Tensor) -> torch.Tensor:
        # mask: (num_masks, H, W)
        pass


class SequentialTTA(TestTimeAugmentation):
    def __init__(self, augmentations: list[TestTimeAugmentation]):
        self.augmentations = augmentations

    def augment(self, image: Image.Image) -> Image.Image:
        for aug in self.augmentations:
            image = aug.augment(image)
        return image

    def deaugment_masks(self, masks: torch.Tensor) -> torch.Tensor:
        for aug in reversed(self.augmentations):
            masks = aug.deaugment_masks(masks)
        return masks


class HorizontalFlipTTA(TestTimeAugmentation):
    def augment(self, image: Image.Image) -> Image.Image:
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    def deaugment_masks(self, masks: torch.Tensor) -> torch.Tensor:
        # mask: (num_masks, H, W)
        masks = masks.flip(-1)
        return masks


class ZoomOutTTA(TestTimeAugmentation):
    def __init__(self, zoom_out_factor: float = 0.9):
        self.zoom_out_factor = zoom_out_factor

    def augment(self, image: Image.Image) -> Image.Image:
        W, H = image.size
        new_W = int(W * self.zoom_out_factor)
        new_H = int(H * self.zoom_out_factor)
        resized_image = image.resize((new_W, new_H), resample=Image.BILINEAR)

        # Create a new blank image and paste the resized image at the center
        new_image = Image.new("RGB", (W, H), (0, 0, 0))
        upper_left_x = (W - new_W) // 2
        upper_left_y = (H - new_H) // 2
        new_image.paste(resized_image, (upper_left_x, upper_left_y))
        return new_image

    def deaugment_masks(self, masks: torch.Tensor) -> torch.Tensor:
        # mask: (num_masks, H, W)
        # crop and resize
        num_masks, H, W = masks.shape
        new_W = int(W * self.zoom_out_factor)
        new_H = int(H * self.zoom_out_factor)
        upper_left_x = (W - new_W) // 2
        upper_left_y = (H - new_H) // 2
        cropped_masks = masks[
            :, upper_left_y : upper_left_y + new_H, upper_left_x : upper_left_x + new_W
        ]
        resized_masks = torch.nn.functional.interpolate(
            cropped_masks.unsqueeze(1),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        return resized_masks


class BrightnessContrastTTA(TestTimeAugmentation):
    def __init__(self, brightness_factor: float = 1.1, contrast_factor: float = 1.1):
        self.brightness_factor = brightness_factor
        self.contrast_factor = contrast_factor

    def augment(self, image: Image.Image) -> Image.Image:
        # Adjust brightness
        enhancer = ImageEnhance.Brightness(image)
        image = enhancer.enhance(self.brightness_factor)
        # Adjust contrast
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(self.contrast_factor)
        return image

    def deaugment_masks(self, masks: torch.Tensor) -> torch.Tensor:
        # Brightness and contrast adjustments do not affect mask positions,
        # so we can return the masks as they are.
        return masks


class NoopTTA(TestTimeAugmentation):
    def augment(self, image: Image.Image) -> Image.Image:
        return image

    def deaugment_masks(self, masks: torch.Tensor) -> torch.Tensor:
        return masks


def get_item_from_prompt_file(prompt_file: Path):
    with open(prompt_file, "r") as f:
        prompt = f.read().strip()

    existing_items = [item for item in items if item in prompt]
    return existing_items


def predict_on_image(image: Image.Image, keywords: list[str]):
    inference_state = processor.set_image(image)

    # Prompt the model with text
    gathered_masks = []
    for keyword in keywords:
        output = processor.set_text_prompt(state=inference_state, prompt=keyword)

        # Get the masks, bounding boxes, and scores
        gathered_masks.append(output["masks"])

    return gathered_masks


def mask_iou(mask1: torch.Tensor, mask2: torch.Tensor) -> float:
    """
    mask1, mask2: (H, W) boolean or float masks
    Returns IoU as float.
    """
    m1 = mask1 > 0.5
    m2 = mask2 > 0.5
    intersection = (m1 & m2).sum().item()
    union = (m1 | m2).sum().item()
    if union == 0:
        return 0.0
    return intersection / union


def mask_deduplicate(
    masks: torch.Tensor, iou_threshold: float = 0.7, strategy: str = "vote"
) -> torch.Tensor:
    """
    masks: (N, H, W), binary or float tensor.

    Strategy:
      - "vote": average masks within each cluster and threshold at 0.5
      - "any":  OR masks within each cluster (if any mask activates a pixel → final mask activates)
    """
    assert strategy in ["vote", "any"]

    N = masks.shape[0]
    used = [False] * N
    clusters = []

    # Create clusters based on IoU connectivity
    for i in range(N):
        if used[i]:
            continue

        # create a new cluster starting from mask i
        cluster = [i]
        used[i] = True

        for j in range(i + 1, N):
            if used[j]:
                continue
            iou = mask_iou(masks[i], masks[j])
            if iou >= iou_threshold:
                cluster.append(j)
                used[j] = True

        clusters.append(cluster)

    # Combine masks inside each cluster
    dedup_masks = []

    for cluster in clusters:
        cluster_masks = masks[cluster]  # (k, H, W)

        if strategy == "vote":
            # Average and threshold
            combined = cluster_masks.mean(dim=0)
            combined = (combined > 0.5).float()
        elif strategy == "any":
            # OR mask
            combined = (cluster_masks > 0.5).any(dim=0).float()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        dedup_masks.append(combined)

    # Stack final masks: (num_clusters, H, W)
    return torch.stack(dedup_masks, dim=0)


def overlay_masks(image: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """
    Overlay masks on the image with random colors and borders.

    image: BGR array (H, W, 3)
    masks: (N, H, W) binary masks
    """
    overlaid_image = image
    H, W = image.shape[:2]

    for mask in masks:
        mask = mask
        color = np.random.randint(0, 255, size=(3,), dtype=np.uint8)
        # Create colored mask
        colored_mask = np.zeros((H, W, 3), dtype=np.uint8)
        colored_mask[mask] = color
        # Blend the colored mask with the image
        overlaid_image = cv2.addWeighted(overlaid_image, 1.0, colored_mask, 0.5, 0)
        # Create border
        dilated_mask = binary_dilation(mask, structure=np.ones((7, 7)))
        border = dilated_mask & (~mask)
        overlaid_image[border] = [255, 255, 255]  # white border
    return overlaid_image


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def main():
    tta_strategies = [
        NoopTTA(),
        HorizontalFlipTTA(),
        SequentialTTA(
            [
                BrightnessContrastTTA(brightness_factor=0.98, contrast_factor=1.12),
                ZoomOutTTA(0.94),
            ]
        ),
    ]

    image_path = "foreground_seg_examples/example4-products.png"
    exist_items = """
    iPhone box (blue gradient)

    iPhone box (blue wave)
    
    White iPhone (back view)
    
    Red snack bag (Holjjuo)
    
    Green snack bag (Solo)
    
    Brown plastic bottle (Nongfu Spring)
    
    Black iPhone (back view)
    
    Wooden phone case
    
    White iPhone (front view, screen off)
    
    White instant oatmeal bag
    
    Green soda can (Sprite)
    
    Brown snack box (Gaovo)
    
    iPhone (in box, screen on)
    
    Black iPhone (front view, screen off)
    
    Yellow snack bag (Kapo)
    
    Small orange snack bag (Jous, left)
    
    Small orange snack bag (Jous, right)
    
    Brown sausage snack box
    
    White electronics box (LFLFN)
    
    Pink portable charger
    
    White smartphone (screen on, orange graphic)
    
    iPhone 14 Pro box
    
    Red snack bag (Oishi)
    """
    exist_items = [
        item.strip() for item in exist_items.split("\n") if item.strip() if item.strip()
    ]

    image = Image.open(image_path).convert("RGB")

    # perform TTA
    all_masks = []
    for tta in tta_strategies:
        augmented_image = tta.augment(image)
        predict_on_image(augmented_image, exist_items)
        masks_list = predict_on_image(augmented_image, exist_items)
        masks = torch.cat(masks_list, dim=0)  # (num_masks, H, W)
        if masks.shape[0] == 0:
            continue
        masks = masks.reshape(-1, masks.shape[-2], masks.shape[-1])
        masks = mask_deduplicate(masks, iou_threshold=0.7, strategy="any")
        masks = tta.deaugment_masks(masks)
        all_masks.append(masks)
    # Combine all masks from different TTA strategies
    if len(all_masks) == 0:
        print("No masks detected.")
        return
    all_masks = torch.cat(all_masks, dim=0)  # (total_num_masks, H, W)
    # Deduplicate masks
    deduplicated_masks = mask_deduplicate(all_masks, iou_threshold=0.7, strategy="vote")
    # display overlaid masks with random color and border
    deduplicated_masks = deduplicated_masks.cpu().numpy().astype(np.bool_)
    combined_mask = (
        deduplicated_masks.any(axis=0).astype(np.uint8).astype("uint8") * 255
    )

    # get masked area as foreground, with black background
    prefix = Path(image_path).stem
    orig_image = cv2.imread(image_path)
    orig_image[combined_mask == 0] = 0
    cv2.imwrite(
        f"gemini_outputs/{prefix}.foreground.png",
        orig_image,
    )
    # get unmasked area as background, with black foreground
    orig_image = cv2.imread(image_path)
    orig_image[combined_mask != 0] = 0
    cv2.imwrite(
        f"gemini_outputs/{prefix}.background.png",
        orig_image,
    )


if __name__ == "__main__":
    main()
