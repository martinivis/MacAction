import cv2
import os
from os.path import join
import numpy as np
import matplotlib.pyplot as plt

def load_images(images_path, image_files):

    images_np = []

    for fname in image_files:
        img_path = join(images_path, fname)
        img = cv2.imread(img_path)  # shape: (H, W, 3), BGR
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # convert to RGB
            images_np.append(img)

    return images_np


def load_videos(videos_path, video_files, target_size=(500, 500)):
    videos_np = []

    for fname in video_files:
        vid_path = join(videos_path, fname)
        cap = cv2.VideoCapture(vid_path)

        frames = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Resize (width, height!)
            frame = cv2.resize(frame, target_size)

            frames.append(frame)

        cap.release()

        if frames:
            video_array = np.stack(frames)  # (T, 500, 500, 3)
            videos_np.append(video_array)

    return videos_np

def compute_spatial_frequency_energy(img):
    """
    Returns:
        low_energy
        high_energy
        ratio (high / low)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float32) / 255.0

    # 2D FFT
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)

    magnitude = np.abs(fshift)**2  # power spectrum

    h, w = gray.shape
    cy, cx = h // 2, w // 2

    # Create radial distance map
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx)**2 + (y - cy)**2)

    # Normalize radius
    r = r / r.max()

    # Define frequency bands
    low_mask = r < 0.2
    high_mask = r > 0.5

    low_energy = magnitude[low_mask].sum()
    high_energy = magnitude[high_mask].sum()

    # Normalize values by total magnitude
    total = magnitude.sum()
    low_energy /= total
    high_energy /= total

    ratio = high_energy / (low_energy + 1e-8)

    return low_energy, high_energy, ratio

def compute_spatial_frequency_video(video):
    lows, highs, ratios = [], [], []

    for frame in video:
        low, high, ratio = compute_spatial_frequency_energy(frame)
        lows.append(low)
        highs.append(high)
        ratios.append(ratio)

    return (
        np.mean(lows),
        np.mean(highs),
        np.mean(ratios)
    )


def compute_edge_count_image(img, low_threshold=100, high_threshold=200, debug=False):
    """
    Compute edge count for a single RGB image.

    Returns:
        edge_count: number of edge pixels
        edge_density: edge_count / total_pixels
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low_threshold, high_threshold)

    if debug:
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))

        ax[0].imshow(img)
        ax[0].set_title("Original")
        ax[0].axis("off")

        ax[1].imshow(gray, cmap='gray')
        ax[1].set_title("Grayscale")
        ax[1].axis("off")

        ax[2].imshow(edges, cmap='gray')
        ax[2].set_title("Canny Edges")
        ax[2].axis("off")

        #plt.tight_layout()
        plt.show()
        plt.pause(5)  #
        plt.close()

    edge_count = np.count_nonzero(edges)
    edge_density = edge_count / edges.size

    return edge_count, edge_density


def compute_edge_count_video(video, low_threshold=100, high_threshold=200, aggregate="mean"):
    """
    Compute edge count for an RGB video array of shape (T, H, W, 3).

    aggregate:
        'mean'  -> average edge count across frames
        'sum'   -> sum over frames
        'max'   -> max across frames

    Returns:
        edge_count_agg
        edge_density_agg
    """
    frame_edge_counts = []
    frame_edge_densities = []

    for frame in video:
        edge_count, edge_density = compute_edge_count_image(
            frame,
            low_threshold=low_threshold,
            high_threshold=high_threshold
        )
        frame_edge_counts.append(edge_count)
        frame_edge_densities.append(edge_density)

    if len(frame_edge_counts) == 0:
        return np.nan, np.nan

    if aggregate == "mean":
        return np.mean(frame_edge_counts), np.mean(frame_edge_densities)
    elif aggregate == "sum":
        return np.sum(frame_edge_counts), np.sum(frame_edge_densities)
    elif aggregate == "max":
        return np.max(frame_edge_counts), np.max(frame_edge_densities)
    else:
        raise ValueError("aggregate must be 'mean', 'sum', or 'max'")



def compute_rms_image(img):
    """
    Compute RMS contrast for an RGB image.
    Returns:
        rms (float)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float32) / 255.0  # normalize

    rms = np.sqrt(np.mean((gray - np.mean(gray)) ** 2))

    return rms

def compute_rms_video(video):
    """
    Compute RMS contrast for a video (mean across frames).
    video shape: (T, H, W, 3)
    """
    rms_vals = []

    for frame in video:
        rms_vals.append(compute_rms_image(frame))

    return np.mean(rms_vals) if len(rms_vals) > 0 else np.nan


def find_index_by_substring(file_list, cond_string):
    for i, fname in enumerate(file_list):
        if cond_string in fname:
            return i
    return None  # not found


import pysaliency

def get_itti_koch_model(model_location="models", variant="IttiKoch"):
    """
    Create a pysaliency Itti/Koch model.

    variant:
        "IttiKoch"      -> classic IttiKoch wrapper
        "GBVSIttiKoch"  -> GBVS Itti-Koch variant, often easier with Octave
    """
    os.makedirs(model_location, exist_ok=True)

    if variant == "IttiKoch":

        path_to_zip = r"L:\OneDrive - UT Cloud\Backups\PhD_Documents\Papers\MacAction - Paper\PaperFinal\PlosBiology\Review\General\SaliencyToolbox-main\SaliencyToolbox-main"

        return pysaliency.IttiKoch(location=model_location, saliency_toolbox_archive=path_to_zip)
    elif variant == "GBVSIttiKoch":
        return pysaliency.GBVSIttiKoch(location=model_location)
    else:
        raise ValueError("variant must be 'IttiKoch' or 'GBVSIttiKoch'")

def normalize_saliency_map(smap, eps=1e-8):
    smap = np.asarray(smap, dtype=np.float32)
    smap = smap - np.nanmin(smap)
    smap = smap / (np.nanmax(smap) + eps)
    return smap

def itti_koch_saliency_image(
    img,
    model=None,
    model_location="models",
    variant="IttiKoch",
    normalize=True,
):
    """
    Compute Itti & Koch saliency map for one RGB image.

    Args:
        img: RGB np.ndarray, shape (H, W, 3)
        model: optional preloaded pysaliency model
        model_location: where pysaliency stores/downloads model files
        variant: "IttiKoch" or "GBVSIttiKoch"
        normalize: return map scaled to [0, 1]

    Returns:
        saliency_map: np.ndarray, shape (H, W)
    """


    if model is None:
        model = get_itti_koch_model(model_location, variant)

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {img.shape}")

    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (img * 255).clip(0, 255).astype(np.uint8)
        else:
            img = img.clip(0, 255).astype(np.uint8)

    smap = model.saliency_map(img)

    # Ensure map matches original image size
    if smap.shape[:2] != img.shape[:2]:
        smap = cv2.resize(
            smap,
            (img.shape[1], img.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    if normalize:
        smap = normalize_saliency_map(smap)

    return smap

def itti_koch_saliency_video(
    video,
    model=None,
    model_location="models",
    variant="IttiKoch",
    normalize=True,
):
    """
    Compute Itti & Koch saliency maps for a video.

    Args:
        video: RGB np.ndarray, shape (T, H, W, 3)

    Returns:
        saliency_maps: np.ndarray, shape (T, H, W)
    """
    if model is None:
        model = get_itti_koch_model(model_location, variant)

    maps = [
        itti_koch_saliency_image(
            frame,
            model=model,
            model_location=model_location,
            variant=variant,
            normalize=normalize,
        )
        for frame in video
    ]

    return np.stack(maps)

from scipy import ndimage

def summarize_saliency_map(smap, thresholds=(0.50, 0.65, 0.80), eps=1e-8):
    """
    Compute simple summary features for a saliency map.
    """
    smap = normalize_saliency_map(smap, eps=eps)

    peak_value = float(np.max(smap))
    mean_value = float(np.mean(smap))
    std_value = float(np.std(smap))

    #salient_mask = smap >= threshold
    #salient_area = float(np.mean(salient_mask))

    cy, cx = ndimage.center_of_mass(smap + eps)

    entropy = -np.sum(
        (smap / (smap.sum() + eps)) *
        np.log2((smap / (smap.sum() + eps)) + eps)
    )

    summary = {
        "saliency_peak": peak_value,
        "saliency_mean": mean_value,
        "saliency_std": std_value,
        "saliency_entropy": float(entropy),
        "center_of_mass_x": float(cx),
        "center_of_mass_y": float(cy),
    }

    for t in thresholds:
        salient_mask = smap >= t
        summary[f"salient_area_ratio_{int(t * 100)}"] = float(np.mean(salient_mask))


    return summary


def summarize_saliency_video(saliency_maps):
    """
    Mean saliency summary over frames.
    """
    frame_stats = [
        summarize_saliency_map(smap)
        for smap in saliency_maps
    ]

    keys = frame_stats[0].keys()
    return {
        key: float(np.mean([fs[key] for fs in frame_stats]))
        for key in keys
    }


def plot_saliency_overlay(img, smap, alpha=0.45, cmap="jet"):
    """
    Visualize saliency over RGB image.
    """
    smap = normalize_saliency_map(smap)

    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(img)
    plt.imshow(smap, cmap=cmap, alpha=alpha)
    plt.title("Itti-Koch saliency")
    plt.axis("off")

    plt.tight_layout()
    plt.show()