"""Torch-free constants shared by training (data/loaders.py) and serving (inference.py)."""

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FPS = 30.0  # TSFabrics camera frame rate; events and alarm rates are timed with it
