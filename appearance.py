import numpy as np
from PIL import Image
import torch
import clip

device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)

# color palette — maps color names to RGB ranges
COLOR_PALETTE = {
    "red":    ([150, 0, 0],   [255, 80, 80]),
    "blue":   ([0, 0, 150],   [80, 80, 255]),
    "green":  ([0, 100, 0],   [80, 255, 80]),
    "black":  ([0, 0, 0],     [60, 60, 60]),
    "white":  ([180, 180, 180], [255, 255, 255]),
    "yellow": ([180, 180, 0], [255, 255, 80]),
    "grey":   ([80, 80, 80],  [179, 179, 179]),
    "orange": ([180, 80, 0],  [255, 160, 80]),
    "brown":  ([80, 40, 0],   [160, 100, 60]),
    "pink":   ([200, 100, 150], [255, 180, 210]),
}

def get_dominant_colors(pil_image, top_n=2):
    """
    Returns the top N dominant color names in a cropped image.
    Simple approach: resize to tiny image, average color regions.
    """
    # resize to small size to get average colors quickly
    small = pil_image.resize((50, 50)).convert("RGB")
    pixels = np.array(small).reshape(-1, 3)

    color_counts = {name: 0 for name in COLOR_PALETTE}

    for pixel in pixels:
        r, g, b = pixel
        for color_name, (low, high) in COLOR_PALETTE.items():
            if (low[0] <= r <= high[0] and
                low[1] <= g <= high[1] and
                low[2] <= b <= high[2]):
                color_counts[color_name] += 1

    # sort by count, return top N that actually matched
    sorted_colors = sorted(color_counts.items(), key=lambda x: x[1], reverse=True)
    dominant = [name for name, count in sorted_colors[:top_n] if count > 0]
    return dominant if dominant else ["unknown"]

def describe_crop(pil_image, label):
    """
    Uses CLIP zero-shot classification to describe appearance.
    Picks the best matching description from a set of candidates.
    """
    candidates = []

    if label == "person":
        candidates = [
            "person in dark clothing",
            "person in light clothing",
            "person in red clothing",
            "person in blue clothing",
            "person in white clothing",
            "person in black clothing",
            "person wearing a jacket",
            "person wearing a shirt",
            "person standing",
            "person sitting",
            "person walking",
        ]
    elif label in ["suitcase", "backpack", "handbag"]:
        candidates = [
            "black suitcase",
            "dark colored bag",
            "light colored bag",
            "large luggage",
            "small bag",
        ]
    else:
        candidates = [
            f"dark {label}",
            f"light {label}",
            f"large {label}",
            f"small {label}",
        ]

    if not candidates:
        return None

    # tokenize all candidates
    text_tokens = clip.tokenize(candidates).to(device)
    image_input = clip_preprocess(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        image_features = clip_model.encode_image(image_input)
        text_features = clip_model.encode_text(text_tokens)

        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        similarities = (image_features @ text_features.T).squeeze(0)
        best_idx = similarities.argmax().item()

    return candidates[best_idx]