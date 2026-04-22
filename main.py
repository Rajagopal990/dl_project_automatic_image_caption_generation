import argparse
import functools
import io
import os
import re
import subprocess
import sys
import textwrap

import torch
from PIL import Image, ImageDraw
from torchvision import models
from torchvision.models.detection import fasterrcnn_resnet50_fpn

from ann_label_predictor import ANN_LabelPredictor
from cnn_object_detector import CNN_ObjectDetector, ImagePreprocessor
from gan_cnn_pipeline import FullCaptioningPipeline
from human_output import build_semantic_summary, compose_semantic_caption
from lstm_caption_generator import LSTM_CaptionGenerator, Vocabulary
from prompt_engineer import PromptEngineer
from transformers import pipeline as hf_pipeline


LOCATION_HINTS = {
    "airplane": "in the sky",
    "automobile": "on a road",
    "bird": "outdoors",
    "cat": "in an indoor space",
    "deer": "in a natural area",
    "dog": "in an open area",
    "frog": "near water",
    "horse": "in a field",
    "ship": "on the water",
    "truck": "on a road",
}

ACTION_HINTS = {
    "airplane": "is flying",
    "automobile": "is moving",
    "bird": "is resting",
    "cat": "is sitting",
    "deer": "is standing",
    "dog": "is standing",
    "frog": "is resting",
    "horse": "is standing",
    "ship": "is floating",
    "truck": "is parked",
}


class ModernImageCaptioner:
    """Caption real-world images with a pretrained vision-language model."""

    MODEL_NAME = "Salesforce/blip-image-captioning-base"

    def __init__(self, device="cpu"):
        pipeline_device = 0 if str(device).startswith("cuda") and torch.cuda.is_available() else -1
        print(f"[Main] Loading caption model: {self.MODEL_NAME}")
        self.model = hf_pipeline(
            "image-to-text",
            model=self.MODEL_NAME,
            device=pipeline_device,
        )

    def generate(self, image):
        output = self.model(image)
        if not output:
            return ""
        return output[0].get("generated_text", "").strip()


@functools.lru_cache(maxsize=2)
def get_modern_captioner(device="cpu"):
    return ModernImageCaptioner(device=device)


class VisualSubjectClassifier:
    """Classify the main image subject from the pixels themselves."""

    def __init__(self):
        weights = models.ResNet50_Weights.DEFAULT
        self.model = models.resnet50(weights=weights)
        self.model.eval()
        self.categories = weights.meta["categories"]
        self.transform = weights.transforms()

    def predict(self, pil_image):
        with torch.no_grad():
            logits = self.model(self.transform(pil_image).unsqueeze(0))
            probs = torch.softmax(logits, dim=1)[0]
            top_prob, top_idx = torch.max(probs, dim=0)
        label = self.categories[top_idx.item()]
        return normalize_visual_label(label), top_prob.item()


@functools.lru_cache(maxsize=1)
def get_visual_subject_classifier():
    return VisualSubjectClassifier()


class VisualObjectDetector:
    """Detect common objects directly from the image with COCO labels."""

    COCO_CATEGORIES = [
        "__background__", "person", "bicycle", "car", "motorcycle", "airplane",
        "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "N/A",
        "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
        "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A", "backpack",
        "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase", "frisbee", "skis",
        "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
        "skateboard", "surfboard", "tennis racket", "bottle", "N/A", "wine glass",
        "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
        "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
        "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A",
        "N/A", "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
        "N/A", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush",
    ]

    def __init__(self):
        weights = models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn(weights=weights)
        self.model.eval()
        self.transform = weights.transforms()

    def detect(self, pil_image, threshold=0.5):
        tensor = self.transform(pil_image).unsqueeze(0)
        with torch.no_grad():
            output = self.model(tensor)[0]

        detections = []
        for label_idx, score in zip(output["labels"].tolist(), output["scores"].tolist()):
            if score < threshold:
                continue
            label = self.COCO_CATEGORIES[label_idx]
            if label != "N/A":
                detections.append(label)
        return detections


@functools.lru_cache(maxsize=1)
def get_visual_object_detector():
    return VisualObjectDetector()


def normalize_visual_label(label):
    """Map ImageNet labels to cleaner dashboard subjects."""
    normalized = label.lower()
    subject_map = {
        "leopard": ("Leopard", "animal"),
        "jaguar": ("Leopard", "animal"),
        "snow leopard": ("Leopard", "animal"),
        "cheetah": ("Cheetah", "animal"),
        "tiger": ("Tiger", "animal"),
        "lion": ("Lion", "animal"),
        "tabby": ("Cat", "animal"),
        "tiger cat": ("Cat", "animal"),
        "persian cat": ("Cat", "animal"),
        "egyptian cat": ("Cat", "animal"),
        "laptop": ("Laptop", "object"),
        "notebook": ("Laptop", "object"),
        "desktop computer": ("Computer", "object"),
        "monitor": ("Computer", "object"),
        "screen": ("Computer", "object"),
    }
    if normalized in subject_map:
        return subject_map[normalized]

    person_like = {"groom", "bridegroom", "scuba diver"}
    if normalized in person_like:
        return "Person", "human"

    return label.title(), "object"


def detect_visual_objects(pil_image):
    """Detect common objects such as person, laptop, chair, and couch."""
    try:
        detector = get_visual_object_detector()
        return detector.detect(pil_image)
    except Exception as exc:
        print(f"[Main] Visual object detector unavailable: {exc}")
        return []


def load_pipeline(checkpoint_dir="checkpoints", device="cpu"):
    """Load the full captioning pipeline and vocabulary."""
    vocab = Vocabulary()
    use_checkpoints = os.path.exists(os.path.join(checkpoint_dir, "vocab.pth"))

    if use_checkpoints:
        word2idx = torch.load(
            os.path.join(checkpoint_dir, "vocab.pth"),
            map_location="cpu",
        )
        vocab.word2idx = word2idx
        vocab.idx2word = {v: k for k, v in word2idx.items()}
        print(f"[Main] Vocab loaded: {len(vocab)} tokens")
    else:
        from train import SAMPLE_CAPTIONS

        vocab.build_from_captions(SAMPLE_CAPTIONS)
        print(f"[Main] Demo vocab: {len(vocab)} tokens")

    cnn = CNN_ObjectDetector(num_classes=10, pretrained=True).to(device)
    ann = ANN_LabelPredictor(input_dim=512, num_classes=10).to(device)
    lstm = LSTM_CaptionGenerator(
        vocab_size=len(vocab),
        embed_dim=128,
        hidden_dim=256,
    ).to(device)

    pipeline = FullCaptioningPipeline(cnn, ann, lstm, vocab).to(device)

    if use_checkpoints:
        cnn.load_state_dict(torch.load(os.path.join(checkpoint_dir, "cnn.pth"), map_location=device))
        ann.load_state_dict(torch.load(os.path.join(checkpoint_dir, "ann.pth"), map_location=device))
        lstm.load_state_dict(torch.load(os.path.join(checkpoint_dir, "lstm.pth"), map_location=device))
        pipeline.generator.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "gan_g.pth"), map_location=device)
        )
        print("[Main] All checkpoints loaded")
    else:
        print("[Main] No checkpoints found - running with demo weights.")
        print("       Run python train.py first to get meaningful captions.")

    pipeline.eval()
    return pipeline, vocab


def refine_caption(raw_caption, label_names, use_prompt_engineer=True):
    """Return refined and creative caption variants."""
    final_caption = raw_caption
    creative_caption = None
    refinement_mode = "rule-based"

    if use_prompt_engineer:
        try:
            pe = PromptEngineer()
            final_caption = pe.refine(raw_caption, label_names, style="refine")
            creative_caption = pe.refine(raw_caption, label_names, style="creative")
            refinement_mode = "transformer"
        except Exception as exc:
            refinement_mode = f"rule-based fallback ({exc})"
            final_caption = PromptEngineer.rule_based_refine(raw_caption, label_names)
    else:
        final_caption = PromptEngineer.rule_based_refine(raw_caption, label_names)

    return {
        "final_caption": final_caption,
        "creative_caption": creative_caption,
        "refinement_mode": refinement_mode,
    }


def _clean_phrase(text):
    text = re.sub(r"\s+", " ", (text or "").strip())
    text = re.sub(r"[.!?]+$", "", text)
    return text


def _extract_subject(raw_caption, class_name):
    cleaned = _clean_phrase(raw_caption).lower()
    for article in ("a ", "an ", "the "):
        if cleaned.startswith(article):
            cleaned = cleaned[len(article):]
            break

    words = cleaned.split()
    if words:
        return words[0]
    return class_name.lower()


def _extract_action(raw_caption, subject):
    cleaned = _clean_phrase(raw_caption).lower()
    if not cleaned:
        return None

    subject_patterns = [
        f"a {subject}",
        f"an {subject}",
        f"the {subject}",
        subject,
    ]
    remainder = cleaned
    for pattern in subject_patterns:
        if remainder.startswith(pattern):
            remainder = remainder[len(pattern):].strip()
            break

    if not remainder:
        return None

    location_markers = (" in ", " on ", " at ", " near ", " by ", " under ", " beside ", " inside ", " outside ")
    cut_points = [remainder.find(marker) for marker in location_markers if marker in remainder]
    if cut_points:
        remainder = remainder[: min(cut_points)].strip()

    if not remainder:
        return None

    if remainder.startswith(("is ", "are ", "was ", "were ")):
        return remainder
    return f"is {remainder}"


def _extract_location(raw_caption):
    cleaned = _clean_phrase(raw_caption).lower()
    match = re.search(
        r"\b(in|on|at|near|by|under|beside|inside|outside|over)\b\s+(.+)$",
        cleaned,
    )
    if not match:
        return None
    return f"{match.group(1)} {match.group(2)}"


def build_structured_caption(raw_caption, refined_caption, class_name, label_names):
    """Keep a lightweight structured summary for the dashboard."""
    subject = _extract_subject(refined_caption or raw_caption, class_name)
    action = _extract_action(refined_caption or raw_caption, subject) or ACTION_HINTS.get(
        class_name.lower(),
        "is present",
    )
    location = _extract_location(refined_caption or raw_caption) or LOCATION_HINTS.get(
        class_name.lower(),
        "in the scene",
    )

    subject_text = subject.capitalize()
    caption = f"Subject: {subject_text}. Action: {action}. Location: {location}."

    if label_names:
        caption += f" Detected labels: {', '.join(label_names[:3])}."

    return caption


def clean_human_caption(text):
    """Normalize caption text into a single human-like sentence."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    text = re.sub(r"^(a picture of|an image of|photo of)\s+", "", text, flags=re.IGNORECASE)
    text = text.strip(" .")
    if not text:
        return "A subject is present in the scene."
    text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        text += "."
    return text


def build_consistent_caption_variants(raw_caption, refined_caption, creative_caption, final_caption, semantic_summary):
    """Keep dashboard caption fields aligned when the visual result overrides a bad legacy caption."""
    semantic_source = semantic_summary.get("semantic_source", "caption-guided")
    if semantic_source == "visual-first":
        aligned_refined = final_caption
        if semantic_summary["type"] == "Animal":
            environment_word = "outdoors" if semantic_summary["environment"] == "Outdoor" else "indoors"
            aligned_creative = f"A {semantic_summary['subject'].lower()} resting {environment_word}."
        elif semantic_summary["action"].lower() == "working on a laptop":
            environment_word = "outdoors" if semantic_summary["environment"] == "Outdoor" else "indoors"
            aligned_creative = f"A {semantic_summary['subject'].lower()} focused on laptop work {environment_word}."
        else:
            aligned_creative = final_caption
        return {
            "raw_caption": final_caption,
            "refined_caption": aligned_refined,
            "creative_caption": clean_human_caption(aligned_creative),
            "caption_source": "visual-semantic",
            "refinement_mode": "visual override",
        }

    return {
        "raw_caption": clean_human_caption(raw_caption),
        "refined_caption": clean_human_caption(refined_caption),
        "creative_caption": clean_human_caption(creative_caption) if creative_caption else None,
        "caption_source": "vision-language" if "vision" in semantic_source else "caption-guided",
        "refinement_mode": "transformer",
    }


def generate_base_caption(pil_image, pipeline, device="cpu"):
    """Prefer a modern image captioning model and fall back to the legacy pipeline."""
    try:
        captioner = get_modern_captioner(device=device)
        caption = clean_human_caption(captioner.generate(pil_image))
        if caption:
            return caption, "vision-language"
    except Exception as exc:
        print(f"[Main] Modern captioner unavailable, falling back to legacy pipeline: {exc}")

    preprocessor = ImagePreprocessor()
    tensor = preprocessor.preprocess(pil_image).to(device)
    result = pipeline.generate_caption(tensor, use_gan=True, beam=True)
    return clean_human_caption(result["captions"][0]), "legacy-lstm"


def detect_visual_subject(pil_image):
    """Detect the main subject directly from the image using ImageNet categories."""
    try:
        classifier = get_visual_subject_classifier()
        (subject, subject_type), score = classifier.predict(pil_image)
        if score >= 0.20:
            return subject, subject_type, score
    except Exception as exc:
        print(f"[Main] Visual subject classifier unavailable: {exc}")
    return "", "", 0.0


def draw_caption_overlay(pil_image, bbox, class_name, final_caption):
    """Draw bounding box and caption directly on an image."""
    canvas = pil_image.copy()
    draw = ImageDraw.Draw(canvas)

    width, height = canvas.size
    x0 = max(0, min(width, bbox[0] * width))
    y0 = max(0, min(height, bbox[1] * height))
    x1 = max(0, min(width, bbox[2] * width))
    y1 = max(0, min(height, bbox[3] * height))

    if x1 <= x0:
        x1 = min(width, x0 + max(4, width * 0.2))
    if y1 <= y0:
        y1 = min(height, y0 + max(4, height * 0.2))

    draw.rectangle([x0, y0, x1, y1], outline="lime", width=4)

    label_y = max(0, y0 - 22)
    draw.rectangle([x0, label_y, min(width, x0 + 180), y0], fill="black")
    draw.text((x0 + 6, label_y + 4), class_name, fill="lime")

    wrapped_caption = textwrap.wrap(final_caption, width=max(24, width // 18))
    line_height = 18
    caption_height = max(52, 20 + line_height * len(wrapped_caption))
    caption_band_top = max(0, height - caption_height)
    draw.rectangle([0, caption_band_top, width, height], fill=(0, 0, 0))
    draw.multiline_text(
        (12, caption_band_top + 12),
        "\n".join(wrapped_caption),
        fill="white",
        spacing=4,
    )
    return canvas


def render_result_image(image, bbox, class_name, final_caption, output_path=None):
    """Create the annotated output image and optionally save it."""
    annotated = draw_caption_overlay(image, bbox, class_name, final_caption)

    if output_path:
        annotated.save(output_path)

    buffer = io.BytesIO()
    annotated.save(buffer, format="PNG")
    buffer.seek(0)
    return annotated, buffer.getvalue()


def run_caption_pipeline(image_source, pipeline, device="cpu", use_prompt_engineer=True):
    """Run full inference and return structured dashboard-friendly data."""
    preprocessor = ImagePreprocessor()

    if isinstance(image_source, Image.Image):
        pil_image = image_source.convert("RGB")
        source_name = "uploaded_image"
    else:
        pil_image = Image.open(image_source).convert("RGB")
        source_name = os.path.splitext(os.path.basename(image_source))[0]

    tensor = preprocessor.preprocess(pil_image).to(device)

    with torch.no_grad():
        cnn_out = pipeline.cnn(tensor)

    bbox = cnn_out["bbox"][0].tolist()
    class_idx = cnn_out["class_logits"].argmax(dim=-1).item()
    class_name = pipeline.ann.label_names[class_idx]

    features = cnn_out["embedding"]
    labels = pipeline.ann.predict_labels(features, top_k=3)[0]
    label_names = [label for label, _ in labels]

    raw_caption, caption_source = generate_base_caption(pil_image, pipeline, device=device)
    detected_objects = detect_visual_objects(pil_image)
    visual_subject, visual_subject_type, visual_subject_score = detect_visual_subject(pil_image)

    if "person" in detected_objects:
        visual_subject = "Person"
        visual_subject_type = "human"
    elif "laptop" in detected_objects and not visual_subject:
        visual_subject = "Laptop"
        visual_subject_type = "object"

    semantic_summary = build_semantic_summary(
        raw_caption,
        visual_subject=visual_subject,
        visual_type=visual_subject_type,
        detected_objects=detected_objects,
    )

    refined = refine_caption(
        raw_caption,
        [semantic_summary["subject"].lower(), semantic_summary["environment"].lower(), *detected_objects[:2]],
        use_prompt_engineer=use_prompt_engineer,
    )
    final_caption = compose_semantic_caption(semantic_summary, refined["final_caption"])
    caption_variants = build_consistent_caption_variants(
        raw_caption=raw_caption,
        refined_caption=refined["final_caption"],
        creative_caption=refined["creative_caption"],
        final_caption=final_caption,
        semantic_summary=semantic_summary,
    )

    output_path = f"{source_name}_dashboard_output.png"
    annotated_image, image_bytes = render_result_image(
        pil_image,
        bbox,
        class_name,
        final_caption,
        output_path=output_path,
    )

    return {
        "detected_class": class_name,
        "bbox": bbox,
        "top_labels": labels,
        "raw_caption": caption_variants["raw_caption"],
        "final_caption": final_caption,
        "refined_caption": caption_variants["refined_caption"],
        "scene_summary": (
            f"Subject: {semantic_summary['subject']} | "
            f"Type: {semantic_summary['type']} | "
            f"Environment: {semantic_summary['environment']} | "
            f"Action: {semantic_summary['action']}"
        ),
        "semantic_summary": semantic_summary,
        "semantic_source": semantic_summary["semantic_source"],
        "caption_source": caption_variants["caption_source"] if semantic_summary["semantic_source"] == "visual-first" else caption_source,
        "visual_subject_score": visual_subject_score,
        "detected_objects": detected_objects,
        "creative_caption": caption_variants["creative_caption"],
        "refinement_mode": caption_variants["refinement_mode"] if semantic_summary["semantic_source"] == "visual-first" else refined["refinement_mode"],
        "original_image": pil_image,
        "annotated_image": annotated_image,
        "annotated_image_bytes": image_bytes,
        "output_path": output_path,
    }


def caption_image(image_path, pipeline, device="cpu", use_prompt_engineer=True, show_plot=True):
    """CLI-friendly wrapper around the structured inference pipeline."""
    result = run_caption_pipeline(
        image_path,
        pipeline,
        device=device,
        use_prompt_engineer=use_prompt_engineer,
    )

    print("\n" + "=" * 60)
    print("  AUTOMATIC IMAGE CAPTIONING SYSTEM - INFERENCE")
    print("=" * 60)
    print(f"\n[Step 1] Detected class : {result['detected_class']}")
    print(
        "[Step 2] Top labels     : "
        + ", ".join([f"{label} ({score:.2f})" for label, score in result["top_labels"]])
    )
    print(f"[Step 3] Raw caption    : {result['raw_caption']}")
    print(f"[Step 4] Final caption  : {result['final_caption']}")
    if result["creative_caption"]:
        print(f"[Step 5] Creative caption: {result['creative_caption']}")
    print(f"[Main] Output saved -> {result['output_path']}")
    print("=" * 60 + "\n")

    if show_plot:
        result["annotated_image"].show()

    return result["final_caption"]


def create_demo_image(path="demo_image.jpg"):
    import numpy as np

    img = Image.fromarray(np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8))
    img.save(path)
    return path


def launch_dashboard():
    """Start the Streamlit dashboard so the user can upload an image from the website."""
    dashboard_path = os.path.join(os.path.dirname(__file__), "dashboard.py")
    print("[Main] Starting the dashboard website...")
    print("[Main] Upload your image from the browser after the page opens.")
    subprocess.run([sys.executable, "-m", "streamlit", "run", dashboard_path], check=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automatic Image Captioning System")
    parser.add_argument("--image", type=str, default=None, help="Path to input image")
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the website dashboard for image upload",
    )
    parser.add_argument("--no-pe", action="store_true", help="Skip prompt engineering")
    parser.add_argument("--no-plot", action="store_true", help="Disable image preview")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    image_path = args.image
    if args.dashboard or image_path is None:
        launch_dashboard()
        sys.exit(0)

    if not os.path.exists(image_path):
        print(f"[Main] Error: image not found at '{image_path}'")
        sys.exit(1)

    device = args.device
    print(f"[Main] Device: {device}")

    pipeline, _ = load_pipeline(device=device)
    caption_image(
        image_path,
        pipeline,
        device=device,
        use_prompt_engineer=not args.no_pe,
        show_plot=not args.no_plot,
    )
