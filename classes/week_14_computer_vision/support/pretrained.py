"""Recompute the small model outputs used by the lecture with the optional model packages."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import load_sample_image
import torch


FOLDER = Path(__file__).parent
FILES = ("beach.jpg", "flower.jpg")
PROMPTS = ("a photo of a dog", "a close-up of a flower", "a photograph of a train")


def extract_clip(images):
    import clip  # github.com/openai/CLIP

    model, preprocess = clip.load("ViT-B/32", device="cpu")
    batch = torch.stack([preprocess(image) for image in images])
    with torch.inference_mode():
        image_vectors = model.encode_image(batch).float()
        text_vectors = model.encode_text(clip.tokenize(PROMPTS)).float()
    np.savez_compressed(FOLDER / "clip_features.npz", images=image_vectors.numpy(),
                        texts=text_vectors.numpy(), prompts=PROMPTS, files=FILES)


def extract_coco():
    from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
    from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large
    from torchvision.transforms.functional import pil_to_tensor

    image = Image.open(FOLDER / "coco_cats.jpg").convert("RGB")
    detector_weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    segmenter_weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
    detector = ssdlite320_mobilenet_v3_large(weights=detector_weights).eval()
    segmenter = lraspp_mobilenet_v3_large(weights=segmenter_weights).eval()
    with torch.inference_mode():
        proposal = detector([pil_to_tensor(image).float()/255])[0]
        scores = segmenter(segmenter_weights.transforms()(image)[None])["out"]
        scores = torch.nn.functional.interpolate(scores, size=(image.height, image.width),
                                                 mode="bilinear", align_corners=False)
    cat = segmenter_weights.meta["categories"].index("cat")
    mask = scores.argmax(1)[0].eq(cat)
    keep = proposal["scores"] > .45
    names = [detector_weights.meta["categories"][i] for i in proposal["labels"][keep]]
    np.savez_compressed(FOLDER / "coco_predictions.npz", mask=mask.numpy(), boxes=proposal["boxes"][keep].numpy(),
                        scores=proposal["scores"][keep].numpy(), names=names)


def extract_imagenet():
    from torchvision.models import resnet34, ResNet34_Weights

    path = FOLDER / "imagenet_predictions.json"
    cases = json.loads(path.read_text())
    weights = ResNet34_Weights.DEFAULT
    transform = weights.transforms()
    model = resnet34(weights=weights).eval()
    for filename, case in cases.items():
        image = Image.open(FOLDER / filename).convert("RGB")
        batch = transform(image)[None]
        with torch.inference_mode():
            probabilities, indices = model(batch).softmax(-1)[0].topk(3)
        labels = [weights.meta["categories"][i] for i in indices]
        case["predictions"] = dict(zip(labels, probabilities.tolist()))
    path.write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["clip", "coco", "imagenet"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.model == "clip":
        photos = [Image.open(FOLDER / FILES[0]).convert("RGB"), Image.fromarray(load_sample_image(FILES[1]))]
        extract_clip(photos)
    elif args.model == "coco":
        extract_coco()
    else:
        extract_imagenet()
