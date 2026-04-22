import re


HUMAN_SUBJECTS = {
    "man", "woman", "person", "boy", "girl", "child", "kid", "people",
    "gentleman", "lady", "male", "female",
}

ANIMAL_SUBJECTS = {
    "lion", "cat", "dog", "horse", "bird", "tiger", "elephant", "bear",
    "cow", "sheep", "goat", "deer", "frog", "zebra", "giraffe", "monkey",
    "rabbit", "fox", "wolf", "fish", "duck", "eagle", "owl", "parrot",
    "leopard", "cheetah",
}

OBJECT_SUBJECTS = {
    "laptop", "computer", "car", "truck", "bus", "bicycle", "bike", "motorcycle",
    "phone", "table", "chair", "sofa", "couch", "boat", "ship", "train",
    "camera", "book", "bottle", "cup", "keyboard", "screen",
}

SUBJECT_ALIASES = {
    "men": "man",
    "women": "woman",
    "people": "person",
    "persons": "person",
    "cars": "car",
    "dogs": "dog",
    "cats": "cat",
    "horses": "horse",
    "birds": "bird",
}

INDOOR_KEYWORDS = {
    "room", "office", "desk", "table", "chair", "sofa", "couch", "laptop",
    "computer", "keyboard", "monitor", "bed", "kitchen", "indoor", "indoors",
    "window", "floor", "wall", "living room", "classroom",
}

OUTDOOR_KEYWORDS = {
    "park", "street", "road", "field", "forest", "beach", "ocean", "sky",
    "mountain", "grass", "tree", "river", "lake", "outdoor", "outdoors",
    "sidewalk", "yard", "farm", "snow", "water", "sand",
}

COMMON_VERBS = {
    "sitting", "standing", "walking", "running", "jumping", "sleeping",
    "eating", "drinking", "typing", "using", "holding", "looking",
    "playing", "riding", "driving", "working", "talking", "smiling",
    "flying", "swimming", "resting", "posing", "lying",
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "with", "and", "of", "in", "on", "at",
    "near", "by", "to", "for", "from", "while", "as",
}


def _normalize_caption_tokens(caption):
    text = re.sub(r"[^a-zA-Z\s]", " ", (caption or "").lower())
    return [SUBJECT_ALIASES.get(token, token) for token in text.split()]


def extract_subject(caption):
    tokens = _normalize_caption_tokens(caption)
    priority_subjects = [*HUMAN_SUBJECTS, *ANIMAL_SUBJECTS, *OBJECT_SUBJECTS]
    for subject in priority_subjects:
        if subject in tokens:
            return subject.capitalize()

    filtered = [token for token in tokens if token not in STOPWORDS]
    if filtered:
        return filtered[0].capitalize()
    return "Subject"


def classify_subject_type(subject):
    normalized = subject.lower()
    if normalized in HUMAN_SUBJECTS:
        return "Human"
    if normalized in ANIMAL_SUBJECTS:
        return "Animal"
    return "Object"


def detect_environment(caption, detected_objects=None, prefer_visual=False, subject_type=""):
    lowered = (caption or "").lower()
    detected_objects = {obj.lower() for obj in (detected_objects or [])}

    indoor_score = sum(1 for keyword in INDOOR_KEYWORDS if keyword in lowered or keyword in detected_objects)
    outdoor_score = sum(1 for keyword in OUTDOOR_KEYWORDS if keyword in lowered or keyword in detected_objects)

    if {"laptop", "tv", "keyboard", "mouse", "couch", "chair", "dining table"} & detected_objects:
        indoor_score += 2
    if {"tree", "horse", "cow", "sheep", "bird"} & detected_objects:
        outdoor_score += 2

    if prefer_visual and subject_type == "Animal" and not indoor_score:
        outdoor_score += 2
    if prefer_visual and {"person", "laptop", "keyboard", "mouse", "chair", "couch"} & detected_objects:
        indoor_score += 2

    if outdoor_score > indoor_score:
        return "Outdoor"
    return "Indoor"


def extract_action(caption, subject, detected_objects=None, prefer_visual=False):
    detected_objects = {obj.lower() for obj in (detected_objects or [])}
    normalized_subject = subject.lower()

    if normalized_subject in HUMAN_SUBJECTS:
        if "laptop" in detected_objects or "computer" in detected_objects:
            return "Working on a laptop"
        if "cell phone" in detected_objects:
            return "Using a phone"
        if {"chair", "couch", "sofa", "bench"} & detected_objects:
            return "Sitting"

    if prefer_visual:
        if normalized_subject in ANIMAL_SUBJECTS:
            return "Resting"
        return "Is present"

    tokens = _normalize_caption_tokens(caption)
    for index, token in enumerate(tokens):
        if token in COMMON_VERBS:
            if token in {"using", "holding", "riding", "driving", "typing", "looking"} and index + 1 < len(tokens):
                return f"{token.capitalize()} {tokens[index + 1]}"
            return token.capitalize()

    lowered = (caption or "").lower()
    match = re.search(r"\b(is|are)\s+([a-z]+(?:ing|ed))(?:\s+([a-z]+))?", lowered)
    if match:
        phrase = " ".join(part for part in match.groups()[1:] if part)
        return phrase.capitalize()

    if normalized_subject in ANIMAL_SUBJECTS:
        return "Resting"
    return "Is present"


def extract_context_phrase(caption, detected_objects=None, prefer_visual=False):
    detected_objects = [obj.lower() for obj in (detected_objects or [])]
    if prefer_visual:
        if "laptop" in detected_objects:
            return "with a laptop"
        if "couch" in detected_objects:
            return "on a couch"
        if "chair" in detected_objects:
            return "on a chair"
        return ""

    lowered = (caption or "").lower().strip()
    patterns = [
        r"\b(on|in|at|near|beside|under)\s+([a-z\s]{2,40})",
        r"\bwith\s+([a-z\s]{2,40})",
    ]
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            if len(match.groups()) == 2:
                phrase = f"{match.group(1)} {match.group(2)}"
            else:
                phrase = f"with {match.group(1)}"
            return re.sub(r"\s+", " ", phrase).strip(" .,")

    if "laptop" in detected_objects:
        return "with a laptop"
    if "couch" in detected_objects:
        return "on a couch"
    if "chair" in detected_objects:
        return "on a chair"
    return ""


def extract_secondary_detail(caption, subject, detected_objects=None, prefer_visual=False):
    normalized_subject = subject.lower()
    for obj in detected_objects or []:
        lowered = obj.lower()
        if lowered != normalized_subject and lowered not in {"person"}:
            return lowered.capitalize()

    if prefer_visual:
        return ""

    tokens = _normalize_caption_tokens(caption)
    for token in tokens:
        if token in STOPWORDS or token == normalized_subject:
            continue
        if token in OBJECT_SUBJECTS or token in ANIMAL_SUBJECTS or token in HUMAN_SUBJECTS:
            return token.capitalize()
    return ""


def build_semantic_summary(caption, visual_subject="", visual_type="", detected_objects=None):
    caption_subject = extract_subject(caption)
    subject = visual_subject.capitalize() if visual_subject else caption_subject
    subject_type = visual_type.capitalize() if visual_type else classify_subject_type(subject)
    prefer_visual = bool(visual_subject) and caption_subject.lower() != subject.lower()

    environment = detect_environment(
        caption,
        detected_objects=detected_objects,
        prefer_visual=prefer_visual,
        subject_type=subject_type,
    )
    action = extract_action(
        caption,
        subject,
        detected_objects=detected_objects,
        prefer_visual=prefer_visual,
    )
    context_phrase = extract_context_phrase(
        caption,
        detected_objects=detected_objects,
        prefer_visual=prefer_visual,
    )
    secondary_detail = extract_secondary_detail(
        caption,
        subject,
        detected_objects=detected_objects,
        prefer_visual=prefer_visual,
    )
    return {
        "subject": subject,
        "type": subject_type,
        "environment": environment,
        "action": action,
        "context_phrase": context_phrase,
        "secondary_detail": secondary_detail,
        "caption_subject": caption_subject,
        "semantic_source": "visual-first" if prefer_visual else "caption-guided",
    }


def compose_semantic_caption(summary, base_caption=""):
    subject = summary["subject"].lower()
    action = summary["action"].lower()
    environment_word = "indoors" if summary["environment"] == "Indoor" else "outdoors"
    context_phrase = summary.get("context_phrase", "").lower()
    secondary_detail = summary.get("secondary_detail", "").lower()
    semantic_source = summary.get("semantic_source", "caption-guided")
    base_caption = re.sub(r"\s+", " ", (base_caption or "").strip())

    if action == "working on a laptop":
        return f"A {subject} is working on a laptop {environment_word}."
    if context_phrase and action != "is present":
        return f"A {subject} is {action} {context_phrase} {environment_word}."
    if secondary_detail and action != "is present":
        article = "an" if secondary_detail[:1] in "aeiou" else "a"
        return f"A {subject} is {action} with {article} {secondary_detail} {environment_word}."
    if action == "resting":
        return f"A {subject} is resting {environment_word}."
    if base_caption and semantic_source != "visual-first":
        cleaned = base_caption[0].upper() + base_caption[1:]
        if cleaned[-1] not in ".!?":
            cleaned += "."
        return cleaned
    if action == "is present":
        return f"A {subject} is visible {environment_word}."
    return f"A {subject} is {action} {environment_word}."
