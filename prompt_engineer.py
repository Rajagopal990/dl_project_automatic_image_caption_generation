# ============================================================
# MODULE 4: Prompt Engineering - Caption Refinement
# ============================================================
"""
Uses a local HuggingFace text2text model (FLAN-T5-small) to
refine/polish raw LSTM-generated captions via prompt templates.
No API key required — fully offline.
"""

import re
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch


class PromptEngineer:
    """
    Refines raw machine-generated captions using prompt engineering
    with a FLAN-T5 model loaded locally.
    """

    MODEL_NAME = "google/flan-t5-small"  # ~300 MB, runs on CPU

    # ── Prompt templates ──────────────────────────────────────────────────────
    TEMPLATES = {
        "refine": (
            "Rewrite this image caption as a natural, human-like description of the image. "
            "Mention the main subject, what the subject is doing, and the setting in one sentence: "
            '"{caption}". '
            "Labels detected: {labels}. "
            "Output only the improved caption."
        ),
        "expand": (
            "Expand this short image description into one vivid sentence: "
            '"{caption}". '
            "Detected objects: {labels}. "
            "Keep it under 20 words."
        ),
        "formal": (
            "Convert this image caption to formal English: "
            '"{caption}". '
            "Output only the formal caption."
        ),
        "creative": (
            "Write a creative, poetic image caption inspired by: "
            '"{caption}". '
            "Include references to: {labels}. "
            "One sentence only."
        ),
    }

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[PromptEngineer] Loading {self.MODEL_NAME} on {self.device}...")
        self.tokenizer = T5Tokenizer.from_pretrained(self.MODEL_NAME)
        self.model = T5ForConditionalGeneration.from_pretrained(self.MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()
        print("[PromptEngineer] Model loaded ✓")

    def _build_prompt(self, raw_caption, labels, style="refine"):
        template = self.TEMPLATES.get(style, self.TEMPLATES["refine"])
        label_str = ", ".join(labels) if labels else "unknown"
        return template.format(caption=raw_caption, labels=label_str)

    def refine(self, raw_caption, labels=None, style="refine",
               max_new_tokens=60, num_beams=4):
        """
        Refine a raw caption using the selected prompt style.

        Args:
            raw_caption (str): Caption from LSTM generator.
            labels (list): Top-predicted labels from ANN.
            style (str): One of 'refine', 'expand', 'formal', 'creative'.
            max_new_tokens (int): Max output tokens.
            num_beams (int): Beam width for decoding.

        Returns:
            str: Refined caption.
        """
        labels = labels or []
        prompt = self._build_prompt(raw_caption, labels, style)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=256,
            truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=2,
            )

        refined = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return self._post_process(refined)

    def _post_process(self, text):
        """Clean up model output."""
        text = text.strip()
        # Capitalise first letter
        if text:
            text = text[0].upper() + text[1:]
        # Ensure ends with period
        if text and text[-1] not in ".!?":
            text += "."
        return text

    def multi_style_refine(self, raw_caption, labels=None):
        """Generate captions in all styles and return a dict."""
        results = {}
        for style in self.TEMPLATES:
            try:
                results[style] = self.refine(raw_caption, labels, style)
            except Exception as e:
                results[style] = f"[Error: {e}]"
        return results

    # ── Rule-based fallback (no model needed) ─────────────────────────────────
    @staticmethod
    def rule_based_refine(raw_caption, labels=None):
        """
        Lightweight rule-based caption polisher (no model required).
        Used as fallback when transformers are unavailable.
        """
        text = raw_caption.strip().lower()
        # Remove repeated words
        words = text.split()
        seen, cleaned = set(), []
        for w in words:
            if w not in seen:
                cleaned.append(w)
                seen.add(w)
        text = " ".join(cleaned)

        # Basic grammar fixes
        text = re.sub(r'\ba\s([aeiou])', r'an \1', text)
        text = text[0].upper() + text[1:] if text else text
        if not text.endswith((".","!","?")):
            text += "."

        if labels:
            label_str = " and ".join(labels[:2])
            text = text.rstrip(".") + f", featuring {label_str}."

        return text


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    raw = "a dog sit on chair near window"
    labels = ["dog", "furniture", "indoor"]

    # Rule-based (always available)
    print("[PromptEngineer] Rule-based:", PromptEngineer.rule_based_refine(raw, labels))

    # Model-based (requires internet for first download)
    try:
        pe = PromptEngineer()
        refined = pe.refine(raw, labels, style="refine")
        print(f"[PromptEngineer] Refined  : {refined}")
        creative = pe.refine(raw, labels, style="creative")
        print(f"[PromptEngineer] Creative : {creative}")
    except Exception as e:
        print(f"[PromptEngineer] Model not available ({e}). Using rule-based only.")
