"""A controlled, harder synthetic detection task ("shapes-hard").

Four classes with a deliberate long tail (box 45 %, disc 30 %, triangle 17 %,
bar 8 %), small and overlapping objects, low-contrast colours and background
clutter, so that a small detector makes all four error types the studio's
Error Analysis separates. Every image is a pure function of (split, index, seed).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

CLASSES = ("box", "disc", "triangle", "bar")
WEIGHTS = (0.45, 0.30, 0.17, 0.08)
SPLITS = {"train": 600, "pool": 200, "test": 200}
SIZE = 160


def _shape(draw, cls, x1, y1, x2, y2, colour):
    if cls == "box":
        draw.rectangle((x1, y1, x2, y2), fill=colour)
    elif cls == "disc":
        draw.ellipse((x1, y1, x2, y2), fill=colour)
    elif cls == "triangle":
        draw.polygon([((x1 + x2) / 2, y1), (x2, y2), (x1, y2)], fill=colour)
    else:  # bar: a thin rectangle, long side horizontal or vertical
        draw.rectangle((x1, y1, x2, y2), fill=colour)


def render(rng: random.Random):
    bg = tuple(rng.randint(60, 190) for _ in range(3))
    image = Image.new("RGB", (SIZE, SIZE), bg)
    draw = ImageDraw.Draw(image)
    for _ in range(rng.randint(4, 12)):  # clutter strokes, not objects
        c = tuple(min(255, max(0, v + rng.randint(-50, 50))) for v in bg)
        draw.line([(rng.randint(0, SIZE), rng.randint(0, SIZE)) for _ in range(2)], fill=c,
                  width=rng.randint(1, 3))
    objects = []
    for _ in range(rng.randint(1, 6)):
        cls = rng.choices(CLASSES, WEIGHTS)[0]
        s = rng.randint(8, 44)
        if cls == "bar":
            w, h = (s, max(3, s // 5)) if rng.random() < 0.5 else (max(3, s // 5), s)
        else:
            w = h = s
            if cls == "box":
                w = int(s * rng.uniform(0.7, 1.3))
        x1, y1 = rng.randint(0, SIZE - w - 1), rng.randint(0, SIZE - h - 1)
        contrast = rng.choice((25, 45, 90, 140))
        colour = tuple(min(255, max(0, v + rng.choice((-1, 1)) * contrast)) for v in bg)
        _shape(draw, cls, x1, y1, x1 + w, y1 + h, colour)
        objects.append((cls, x1, y1, w, h))
    if rng.random() < 0.3:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.2)))
    return image, objects


def build(root: Path, seed: int = 7) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]
    out = {}
    image_id = ann_id = 0
    for split, count in SPLITS.items():
        rng = random.Random(f"{seed}-{split}")
        images, anns = [], []
        for i in range(count):
            image_id += 1
            img, objs = render(rng)
            name = f"{split}_{i:04d}.png"
            img.save(root / "images" / name)
            images.append({"id": image_id, "file_name": name, "width": SIZE, "height": SIZE})
            for cls, x, y, w, h in objs:
                ann_id += 1
                anns.append({"id": ann_id, "image_id": image_id,
                             "category_id": CLASSES.index(cls) + 1, "bbox": [x, y, w, h],
                             "area": w * h, "iscrowd": 0})
        path = root / f"{split}.json"
        json.dump({"images": images, "annotations": anns, "categories": cats}, open(path, "w"))
        out[split] = str(path)
    return out


if __name__ == "__main__":
    import sys

    print(build(Path(sys.argv[1])))
