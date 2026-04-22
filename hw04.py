import argparse
import json
import numpy as np

import torch
import torchvision.models as models
from torchvision import transforms

from PIL import Image


def normalize_to_uint8(arr):
    arr = arr.astype(np.float32)
    arr = arr - arr.min()
    max_val = arr.max()
    if max_val > 0:
        arr = arr / max_val
    arr = arr * 255.0
    return arr.astype(np.uint8)


def gradient_to_single_channel_mask(grad_tensor):
    """
    grad_tensor shape: [1, 3, H, W]
    Convert to a single saliency mask by taking absolute gradient magnitude
    across input channels.
    """
    grad = grad_tensor.detach().abs()
    grad = grad.max(dim=1)[0]  # [1, H, W]
    grad = grad.squeeze(0).cpu().numpy()
    return normalize_to_uint8(grad)


def canonical_name(name):
    return str(name).strip().lower().replace(" ", "_")


def find_class_index(class_locations, classname):
    """
    Supports several common JSON layouts, such as:
    1. {"banana": 954, ...}
    2. {"954": ["n07753592", "banana"], ...}
    3. {"banana": "954", ...}
    4. {"954": "banana", ...}
    """
    target = canonical_name(classname)

    if not isinstance(class_locations, dict):
        raise ValueError("imagenet_classids.json must contain a dictionary.")

    # Case 1: key itself is the class name
    for k, v in class_locations.items():
        if canonical_name(k) == target:
            if isinstance(v, int):
                return v
            if isinstance(v, str) and v.isdigit():
                return int(v)
            if isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, int):
                        return item
                    if isinstance(item, str) and item.isdigit():
                        return int(item)

    # Case 2: key is index, value contains the class name
    for k, v in class_locations.items():
        candidates = []

        if isinstance(v, str):
            candidates.append(v)
        elif isinstance(v, (list, tuple)):
            for item in v:
                if isinstance(item, str):
                    candidates.append(item)
        elif isinstance(v, dict):
            for item in v.values():
                if isinstance(item, str):
                    candidates.append(item)

        for candidate in candidates:
            if canonical_name(candidate) == target:
                if isinstance(k, int):
                    return k
                if isinstance(k, str) and k.isdigit():
                    return int(k)

                if isinstance(v, (list, tuple)):
                    for item in v:
                        if isinstance(item, int):
                            return item
                        if isinstance(item, str) and item.isdigit():
                            return int(item)

    raise ValueError(f"Could not find class name '{classname}' in imagenet_classids.json")


def load_model(dnn_name):
    if dnn_name == "convnext":
        model = models.convnext_tiny(weights="DEFAULT")
    elif dnn_name == "alexnet":
        model = models.alexnet(weights="DEFAULT")
    elif dnn_name == "swin":
        model = models.swin_t(weights="DEFAULT")
    else:
        raise ValueError(f"Unsupported model: {dnn_name}")

    model.eval()

    for param in model.parameters():
        param.requires_grad = False

    return model


def extract_feature_maps(model, input_data, dnn_name):
    """
    Returns feature maps in channel-first form: [B, C, H, W]
    AlexNet and ConvNeXt already produce channel-first features.
    Swin's features are channel-last before the final permute.
    """
    feature_maps = model.features(input_data)

    if dnn_name == "swin":
        # Swin features are [B, H, W, C], convert to [B, C, H, W]
        feature_maps = feature_maps.permute(0, 3, 1, 2)

    return feature_maps


def build_class_saliency(model, input_data, class_idx):
    """
    Saliency for a specific class output.
    """
    if input_data.grad is not None:
        input_data.grad.zero_()
    model.zero_grad()

    output = model(input_data)

    # Use the selected class score directly
    class_score = output[0, class_idx]
    class_score.backward()

    mask = gradient_to_single_channel_mask(input_data.grad)
    saliency_rgb = np.stack([mask, mask, mask], axis=-1)
    return saliency_rgb


def build_top3_feature_saliency(model, input_data, dnn_name):
    """
    Find the 3 feature channels with highest absolute total activation,
    then backprop each one separately and place them into R, G, and B.
    """
    feature_maps = extract_feature_maps(model, input_data, dnn_name)

    # feature_maps shape: [1, C, H, W]
    channel_scores = feature_maps.abs().sum(dim=(2, 3))[0]
    top3_indices = torch.topk(channel_scores, k=3).indices.tolist()

    saliency_rgb = np.zeros((224, 224, 3), dtype=np.uint8)

    for rgb_channel, fmap_idx in enumerate(top3_indices):
        if input_data.grad is not None:
            input_data.grad.zero_()
        model.zero_grad()

        # Recompute forward pass so we do not need retain_graph=True
        feature_maps = extract_feature_maps(model, input_data, dnn_name)

        # Convert the selected feature map to a scalar
        fmap_score = feature_maps[0, fmap_idx].abs().sum()
        fmap_score.backward()

        mask = gradient_to_single_channel_mask(input_data.grad)
        saliency_rgb[:, :, rgb_channel] = mask

    return saliency_rgb


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dnn",
        required=False,
        type=str,
        default="convnext",
        choices=["convnext", "alexnet", "swin"],
        help="Model to use for feature extraction.",
    )
    parser.add_argument(
        "--image",
        required=True,
        type=str,
        default=None,
        help="Path to an image file for feature extraction.",
    )
    parser.add_argument(
        "--classname",
        required=False,
        type=str,
        default=None,
        help="Name of the class whose saliency map we want to save. Top 3 features if None.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=str,
        default=None,
        help="Path prefix to save the extracted features.",
    )

    with open("imagenet_classids.json", "r") as f:
        class_locations = json.load(f)

    args = parser.parse_args()

    test_image = Image.open(args.image).convert("RGB")

    # Save original resized image
    original_resized = test_image.resize((224, 224))
    original_resized.save(f"{args.output}_original.png")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    input_data = transform(test_image).unsqueeze(0).requires_grad_(True)

    model = load_model(args.dnn)

    if args.classname is not None:
        class_idx = find_class_index(class_locations, args.classname)
        saliency_array = build_class_saliency(model, input_data, class_idx)
    else:
        saliency_array = build_top3_feature_saliency(model, input_data, args.dnn)

    saliency_img = Image.fromarray(saliency_array)
    saliency_img.save(f"{args.output}_saliency.png")

    original_array = np.array(original_resized).astype(np.int16)
    saliency_int = saliency_array.astype(np.int16)
    combined_array = np.clip(original_array + saliency_int, 0, 255).astype(np.uint8)

    combined_img = Image.fromarray(combined_array)
    combined_img.save(f"{args.output}_combined.png")