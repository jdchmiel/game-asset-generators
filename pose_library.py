"""Pose generation library for ControlNet OpenPose animation frames.

Defines animation sequences as normalized keypoints and renders them
as skeleton images compatible with ControlNet OpenPose (COCO-18 format).

Keypoint order (OpenPose COCO-18, right-first):
  0: Nose, 1: Neck, 2: RShoulder, 3: RElbow, 4: RWrist,
  5: LShoulder, 6: LElbow, 7: LWrist, 8: RHip, 9: RKnee, 10: RAnkle,
  11: LHip, 12: LKnee, 13: LAnkle, 14: REye, 15: LEye, 16: REar, 17: LEar

Coordinates are normalized (0.0-1.0) relative to canvas, scaled at render time.
"""

import copy
import json
import math
import os
from typing import Any

import numpy as np

POSE_KEYPOINT_NAMES = [
    "nose", "neck",
    "r_shoulder", "r_elbow", "r_wrist",
    "l_shoulder", "l_elbow", "l_wrist",
    "r_hip", "r_knee", "r_ankle",
    "l_hip", "l_knee", "l_ankle",
    "r_eye", "l_eye", "r_ear", "l_ear",
]

LIMB_CONNECTIONS = [
    [1, 0],   # Neck-Nose
    [1, 2],   # Neck-RShoulder
    [2, 3],   # RShoulder-RElbow
    [3, 4],   # RElbow-RWrist
    [1, 5],   # Neck-LShoulder
    [5, 6],   # LShoulder-LElbow
    [6, 7],   # LElbow-LWrist
    [1, 8],   # Neck-RHip
    [8, 9],   # RHip-RKnee
    [9, 10],  # RKnee-RAnkle
    [1, 11],  # Neck-LHip
    [11, 12], # LHip-LKnee
    [12, 13], # LKnee-LAnkle
    [0, 14],  # Nose-REye
    [14, 16], # REye-REar
    [0, 15],  # Nose-LEye
    [15, 17], # LEye-LEar
]

LIMB_COLORS = [
    [255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0],
    [170, 255, 0], [85, 255, 0], [0, 255, 0],
    [0, 255, 85], [0, 255, 170], [0, 255, 255],
    [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255],
    [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85],
]

DEFAULT_POSE = [
    [0.50, 0.12, 1.0],  # 0: nose
    [0.50, 0.20, 1.0],  # 1: neck
    [0.62, 0.22, 1.0],  # 2: r_shoulder
    [0.72, 0.30, 1.0],  # 3: r_elbow
    [0.78, 0.40, 1.0],  # 4: r_wrist
    [0.38, 0.22, 1.0],  # 5: l_shoulder
    [0.28, 0.30, 1.0],  # 6: l_elbow
    [0.22, 0.40, 1.0],  # 7: l_wrist
    [0.55, 0.48, 1.0],  # 8: r_hip
    [0.55, 0.68, 1.0],  # 9: r_knee
    [0.55, 0.88, 1.0],  # 10: r_ankle
    [0.45, 0.48, 1.0],  # 11: l_hip
    [0.45, 0.68, 1.0],  # 12: l_knee
    [0.45, 0.88, 1.0],  # 13: l_ankle
    [0.53, 0.10, 1.0],  # 14: r_eye
    [0.47, 0.10, 1.0],  # 15: l_eye
    [0.55, 0.08, 1.0],  # 16: r_ear
    [0.45, 0.08, 1.0],  # 17: l_ear
]

ANIMATIONS: dict[str, dict[str, Any]] = {
    "idle": {
        "description": "Subtle breathing/idle weight shift",
        "fps": 8,
        "frames": [
            copy.deepcopy(DEFAULT_POSE),
            [
                [0.50, 0.12, 1.0], [0.50, 0.19, 1.0],
                [0.63, 0.21, 1.0], [0.73, 0.29, 1.0], [0.79, 0.39, 1.0],
                [0.37, 0.21, 1.0], [0.27, 0.29, 1.0], [0.21, 0.39, 1.0],
                [0.55, 0.48, 1.0], [0.55, 0.68, 1.0], [0.55, 0.88, 1.0],
                [0.45, 0.48, 1.0], [0.45, 0.68, 1.0], [0.45, 0.88, 1.0],
                [0.53, 0.10, 1.0], [0.47, 0.10, 1.0], [0.55, 0.08, 1.0], [0.45, 0.08, 1.0],
            ],
            [
                [0.50, 0.12, 1.0], [0.50, 0.20, 1.0],
                [0.61, 0.23, 1.0], [0.71, 0.31, 1.0], [0.77, 0.41, 1.0],
                [0.39, 0.23, 1.0], [0.29, 0.31, 1.0], [0.23, 0.41, 1.0],
                [0.55, 0.49, 1.0], [0.55, 0.68, 1.0], [0.55, 0.88, 1.0],
                [0.45, 0.49, 1.0], [0.45, 0.68, 1.0], [0.45, 0.88, 1.0],
                [0.53, 0.10, 1.0], [0.47, 0.10, 1.0], [0.55, 0.08, 1.0], [0.45, 0.08, 1.0],
            ],
        ],
    },
    "walk": {
        "description": "4-frame walk cycle, facing right",
        "fps": 8,
        "frames": [
            [
                [0.48, 0.12, 1.0], [0.50, 0.20, 1.0],
                [0.60, 0.22, 1.0], [0.68, 0.32, 1.0], [0.70, 0.42, 1.0],
                [0.40, 0.22, 1.0], [0.32, 0.32, 1.0], [0.28, 0.42, 1.0],
                [0.55, 0.48, 1.0], [0.62, 0.65, 1.0], [0.65, 0.88, 1.0],
                [0.42, 0.48, 1.0], [0.35, 0.65, 1.0], [0.28, 0.88, 1.0],
                [0.50, 0.10, 1.0], [0.46, 0.10, 1.0], [0.52, 0.08, 1.0], [0.44, 0.08, 1.0],
            ],
            [
                [0.48, 0.12, 1.0], [0.50, 0.19, 1.0],
                [0.60, 0.21, 1.0], [0.67, 0.31, 1.0], [0.69, 0.41, 1.0],
                [0.40, 0.21, 1.0], [0.33, 0.31, 1.0], [0.29, 0.41, 1.0],
                [0.53, 0.47, 1.0], [0.58, 0.62, 1.0], [0.55, 0.88, 1.0],
                [0.44, 0.47, 1.0], [0.48, 0.62, 1.0], [0.55, 0.88, 1.0],
                [0.50, 0.10, 1.0], [0.46, 0.10, 1.0], [0.52, 0.08, 1.0], [0.44, 0.08, 1.0],
            ],
            [
                [0.48, 0.12, 1.0], [0.50, 0.20, 1.0],
                [0.60, 0.22, 1.0], [0.70, 0.42, 1.0], [0.68, 0.32, 1.0],
                [0.40, 0.22, 1.0], [0.28, 0.42, 1.0], [0.32, 0.32, 1.0],
                [0.42, 0.48, 1.0], [0.35, 0.65, 1.0], [0.28, 0.88, 1.0],
                [0.55, 0.48, 1.0], [0.62, 0.65, 1.0], [0.65, 0.88, 1.0],
                [0.50, 0.10, 1.0], [0.46, 0.10, 1.0], [0.52, 0.08, 1.0], [0.44, 0.08, 1.0],
            ],
            [
                [0.48, 0.12, 1.0], [0.50, 0.19, 1.0],
                [0.60, 0.21, 1.0], [0.69, 0.41, 1.0], [0.67, 0.31, 1.0],
                [0.40, 0.21, 1.0], [0.29, 0.41, 1.0], [0.33, 0.31, 1.0],
                [0.44, 0.47, 1.0], [0.48, 0.62, 1.0], [0.55, 0.88, 1.0],
                [0.53, 0.47, 1.0], [0.58, 0.62, 1.0], [0.55, 0.88, 1.0],
                [0.50, 0.10, 1.0], [0.46, 0.10, 1.0], [0.52, 0.08, 1.0], [0.44, 0.08, 1.0],
            ],
        ],
    },
    "attack": {
        "description": "6-frame sword swing attack",
        "fps": 10,
        "frames": [
            [
                [0.48, 0.12, 1.0], [0.48, 0.20, 1.0],
                [0.55, 0.22, 1.0], [0.42, 0.28, 1.0], [0.35, 0.22, 1.0],
                [0.42, 0.22, 1.0], [0.35, 0.30, 1.0], [0.30, 0.38, 1.0],
                [0.50, 0.48, 1.0], [0.55, 0.68, 1.0], [0.58, 0.88, 1.0],
                [0.42, 0.48, 1.0], [0.38, 0.68, 1.0], [0.32, 0.88, 1.0],
                [0.48, 0.10, 1.0], [0.44, 0.10, 1.0], [0.50, 0.08, 1.0], [0.42, 0.08, 1.0],
            ],
            [
                [0.52, 0.12, 1.0], [0.52, 0.20, 1.0],
                [0.62, 0.22, 1.0], [0.70, 0.26, 1.0], [0.78, 0.24, 1.0],
                [0.38, 0.22, 1.0], [0.30, 0.30, 1.0], [0.25, 0.38, 1.0],
                [0.55, 0.48, 1.0], [0.60, 0.68, 1.0], [0.65, 0.88, 1.0],
                [0.42, 0.48, 1.0], [0.38, 0.68, 1.0], [0.32, 0.88, 1.0],
                [0.54, 0.10, 1.0], [0.50, 0.10, 1.0], [0.54, 0.08, 1.0], [0.40, 0.08, 1.0],
            ],
            [
                [0.55, 0.12, 1.0], [0.55, 0.20, 1.0],
                [0.65, 0.22, 1.0], [0.75, 0.24, 1.0], [0.82, 0.22, 1.0],
                [0.35, 0.22, 1.0], [0.28, 0.30, 1.0], [0.22, 0.38, 1.0],
                [0.58, 0.48, 1.0], [0.65, 0.68, 1.0], [0.72, 0.88, 1.0],
                [0.42, 0.48, 1.0], [0.38, 0.68, 1.0], [0.32, 0.88, 1.0],
                [0.57, 0.10, 1.0], [0.53, 0.10, 1.0], [0.56, 0.08, 1.0], [0.38, 0.08, 1.0],
            ],
            [
                [0.55, 0.10, 1.0], [0.55, 0.18, 1.0],
                [0.65, 0.20, 1.0], [0.78, 0.14, 1.0], [0.82, 0.08, 1.0],
                [0.35, 0.22, 1.0], [0.25, 0.32, 1.0], [0.20, 0.42, 1.0],
                [0.58, 0.48, 1.0], [0.65, 0.68, 1.0], [0.72, 0.88, 1.0],
                [0.42, 0.48, 1.0], [0.38, 0.68, 1.0], [0.32, 0.88, 1.0],
                [0.57, 0.08, 1.0], [0.53, 0.08, 1.0], [0.56, 0.06, 1.0], [0.38, 0.06, 1.0],
            ],
            [
                [0.52, 0.12, 1.0], [0.52, 0.20, 1.0],
                [0.62, 0.22, 1.0], [0.72, 0.30, 1.0], [0.76, 0.40, 1.0],
                [0.38, 0.22, 1.0], [0.30, 0.30, 1.0], [0.26, 0.38, 1.0],
                [0.55, 0.48, 1.0], [0.60, 0.68, 1.0], [0.65, 0.88, 1.0],
                [0.42, 0.48, 1.0], [0.38, 0.68, 1.0], [0.32, 0.88, 1.0],
                [0.54, 0.10, 1.0], [0.50, 0.10, 1.0], [0.54, 0.08, 1.0], [0.40, 0.08, 1.0],
            ],
            [
                [0.50, 0.12, 1.0], [0.50, 0.20, 1.0],
                [0.60, 0.22, 1.0], [0.68, 0.30, 1.0], [0.74, 0.38, 1.0],
                [0.40, 0.22, 1.0], [0.32, 0.30, 1.0], [0.26, 0.38, 1.0],
                [0.52, 0.48, 1.0], [0.55, 0.68, 1.0], [0.58, 0.88, 1.0],
                [0.42, 0.48, 1.0], [0.40, 0.68, 1.0], [0.35, 0.88, 1.0],
                [0.52, 0.10, 1.0], [0.48, 0.10, 1.0], [0.52, 0.08, 1.0], [0.42, 0.08, 1.0],
            ],
        ],
    },
    "jump": {
        "description": "4-frame jump sequence",
        "fps": 8,
        "frames": [
            [
                [0.50, 0.22, 1.0], [0.50, 0.30, 1.0],
                [0.60, 0.32, 1.0], [0.68, 0.40, 1.0], [0.72, 0.48, 1.0],
                [0.40, 0.32, 1.0], [0.32, 0.40, 1.0], [0.28, 0.48, 1.0],
                [0.55, 0.55, 1.0], [0.60, 0.70, 1.0], [0.58, 0.88, 1.0],
                [0.45, 0.55, 1.0], [0.40, 0.70, 1.0], [0.42, 0.88, 1.0],
                [0.52, 0.20, 1.0], [0.48, 0.20, 1.0], [0.54, 0.18, 1.0], [0.46, 0.18, 1.0],
            ],
            [
                [0.50, 0.08, 1.0], [0.50, 0.14, 1.0],
                [0.62, 0.16, 1.0], [0.72, 0.10, 1.0], [0.76, 0.04, 1.0],
                [0.38, 0.16, 1.0], [0.28, 0.10, 1.0], [0.24, 0.04, 1.0],
                [0.55, 0.32, 1.0], [0.60, 0.50, 1.0], [0.65, 0.65, 1.0],
                [0.45, 0.32, 1.0], [0.40, 0.50, 1.0], [0.35, 0.65, 1.0],
                [0.53, 0.06, 1.0], [0.47, 0.06, 1.0], [0.55, 0.04, 1.0], [0.45, 0.04, 1.0],
            ],
            [
                [0.50, 0.06, 1.0], [0.50, 0.12, 1.0],
                [0.62, 0.14, 1.0], [0.74, 0.12, 1.0], [0.80, 0.10, 1.0],
                [0.38, 0.14, 1.0], [0.26, 0.12, 1.0], [0.20, 0.10, 1.0],
                [0.55, 0.28, 1.0], [0.62, 0.45, 1.0], [0.68, 0.62, 1.0],
                [0.45, 0.28, 1.0], [0.38, 0.45, 1.0], [0.32, 0.62, 1.0],
                [0.53, 0.04, 1.0], [0.47, 0.04, 1.0], [0.55, 0.02, 1.0], [0.45, 0.02, 1.0],
            ],
            [
                [0.50, 0.24, 1.0], [0.50, 0.32, 1.0],
                [0.60, 0.34, 1.0], [0.68, 0.42, 1.0], [0.72, 0.50, 1.0],
                [0.40, 0.34, 1.0], [0.32, 0.42, 1.0], [0.28, 0.50, 1.0],
                [0.55, 0.58, 1.0], [0.60, 0.72, 1.0], [0.58, 0.88, 1.0],
                [0.45, 0.58, 1.0], [0.40, 0.72, 1.0], [0.42, 0.88, 1.0],
                [0.52, 0.22, 1.0], [0.48, 0.22, 1.0], [0.54, 0.20, 1.0], [0.46, 0.20, 1.0],
            ],
        ],
    },
    "hurt": {
        "description": "3-frame hurt/reaction",
        "fps": 10,
        "frames": [
            [
                [0.42, 0.12, 1.0], [0.44, 0.20, 1.0],
                [0.52, 0.22, 1.0], [0.58, 0.32, 1.0], [0.60, 0.42, 1.0],
                [0.36, 0.22, 1.0], [0.28, 0.32, 1.0], [0.24, 0.42, 1.0],
                [0.48, 0.48, 1.0], [0.50, 0.68, 1.0], [0.52, 0.88, 1.0],
                [0.40, 0.48, 1.0], [0.38, 0.68, 1.0], [0.35, 0.88, 1.0],
                [0.42, 0.10, 1.0], [0.38, 0.10, 1.0], [0.44, 0.08, 1.0], [0.36, 0.08, 1.0],
            ],
            [
                [0.48, 0.28, 1.0], [0.48, 0.24, 1.0],
                [0.56, 0.26, 1.0], [0.62, 0.36, 1.0], [0.64, 0.44, 1.0],
                [0.40, 0.26, 1.0], [0.34, 0.36, 1.0], [0.32, 0.44, 1.0],
                [0.50, 0.46, 1.0], [0.52, 0.66, 1.0], [0.54, 0.86, 1.0],
                [0.42, 0.46, 1.0], [0.40, 0.66, 1.0], [0.38, 0.86, 1.0],
                [0.50, 0.26, 1.0], [0.46, 0.26, 1.0], [0.52, 0.24, 1.0], [0.44, 0.24, 1.0],
            ],
            [
                [0.48, 0.14, 1.0], [0.48, 0.22, 1.0],
                [0.58, 0.24, 1.0], [0.64, 0.32, 1.0], [0.66, 0.40, 1.0],
                [0.38, 0.24, 1.0], [0.32, 0.32, 1.0], [0.28, 0.40, 1.0],
                [0.52, 0.50, 1.0], [0.54, 0.70, 1.0], [0.56, 0.88, 1.0],
                [0.42, 0.50, 1.0], [0.40, 0.70, 1.0], [0.38, 0.88, 1.0],
                [0.50, 0.12, 1.0], [0.46, 0.12, 1.0], [0.52, 0.10, 1.0], [0.42, 0.10, 1.0],
            ],
        ],
    },
    "death": {
        "description": "4-frame death/fall",
        "fps": 8,
        "frames": [
            [
                [0.38, 0.14, 1.0], [0.40, 0.22, 1.0],
                [0.48, 0.24, 1.0], [0.52, 0.34, 1.0], [0.54, 0.44, 1.0],
                [0.32, 0.24, 1.0], [0.26, 0.34, 1.0], [0.22, 0.44, 1.0],
                [0.44, 0.50, 1.0], [0.44, 0.70, 1.0], [0.44, 0.88, 1.0],
                [0.36, 0.50, 1.0], [0.36, 0.70, 1.0], [0.36, 0.88, 1.0],
                [0.38, 0.12, 1.0], [0.34, 0.12, 1.0], [0.40, 0.10, 1.0], [0.32, 0.10, 1.0],
            ],
            [
                [0.30, 0.30, 1.0], [0.38, 0.34, 1.0],
                [0.44, 0.32, 1.0], [0.50, 0.28, 1.0], [0.56, 0.24, 1.0],
                [0.44, 0.38, 1.0], [0.50, 0.42, 1.0], [0.56, 0.46, 1.0],
                [0.48, 0.38, 1.0], [0.56, 0.42, 1.0], [0.64, 0.46, 1.0],
                [0.48, 0.42, 1.0], [0.56, 0.48, 1.0], [0.64, 0.52, 1.0],
                [0.28, 0.28, 1.0], [0.32, 0.30, 1.0], [0.30, 0.26, 1.0], [0.34, 0.28, 1.0],
            ],
            [
                [0.20, 0.70, 1.0], [0.30, 0.68, 1.0],
                [0.40, 0.64, 1.0], [0.50, 0.58, 1.0], [0.58, 0.54, 1.0],
                [0.40, 0.72, 1.0], [0.50, 0.78, 1.0], [0.58, 0.82, 1.0],
                [0.50, 0.66, 1.0], [0.62, 0.68, 1.0], [0.74, 0.70, 1.0],
                [0.50, 0.72, 1.0], [0.62, 0.76, 1.0], [0.74, 0.80, 1.0],
                [0.18, 0.68, 1.0], [0.22, 0.70, 1.0], [0.18, 0.66, 1.0], [0.22, 0.68, 1.0],
            ],
            [
                [0.18, 0.72, 1.0], [0.28, 0.70, 1.0],
                [0.38, 0.68, 1.0], [0.48, 0.64, 1.0], [0.56, 0.60, 1.0],
                [0.38, 0.74, 1.0], [0.48, 0.80, 1.0], [0.56, 0.86, 1.0],
                [0.48, 0.70, 1.0], [0.60, 0.72, 1.0], [0.72, 0.74, 1.0],
                [0.48, 0.76, 1.0], [0.60, 0.80, 1.0], [0.72, 0.84, 1.0],
                [0.16, 0.70, 1.0], [0.20, 0.72, 1.0], [0.16, 0.68, 1.0], [0.20, 0.70, 1.0],
            ],
        ],
    },
}


def get_animation(name: str) -> dict[str, Any]:
    """Get an animation definition by name.

    Returns the animation dict with 'frames', 'fps', and 'description'.
    Raises KeyError if not found.
    """
    if name not in ANIMATIONS:
        available = ", ".join(sorted(ANIMATIONS.keys()))
        raise KeyError(f"Animation '{name}' not found. Available: {available}")
    return ANIMATIONS[name]


def get_available_animations() -> list[str]:
    """Return list of available animation names."""
    return sorted(ANIMATIONS.keys())


def mirror_pose(pose: list[list[float]]) -> list[list[float]]:
    """Mirror a pose horizontally (flip left/right for facing direction).

    Mirrors x coordinates around center. Left/right keypoints keep their
    indices — the color coding is part of the visual pattern the model sees,
    so just flipping x produces the correct mirrored skeleton.
    """
    mirrored = [list(kp) for kp in pose]
    for i in range(len(mirrored)):
        mirrored[i][0] = 1.0 - mirrored[i][0]
    return mirrored


def render_pose(
    pose: list[list[float]],
    width: int = 512,
    height: int = 512,
    stick_width: int = 8,
    joint_radius: int = 6,
) -> np.ndarray:
    """Render a pose as a skeleton image for ControlNet OpenPose.

    Args:
        pose: 18 keypoints, each [x, y, confidence] with x,y in 0.0-1.0
        width: Output image width (should be multiple of 64)
        height: Output image height (should be multiple of 64)
        stick_width: Width of limb lines in pixels
        joint_radius: Radius of joint circles in pixels

    Returns:
        RGB numpy array (height, width, 3) with skeleton on black background.
    """
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    scaled = []
    for kp in pose:
        x = int(kp[0] * width)
        y = int(kp[1] * height)
        conf = kp[2] if len(kp) > 2 else 1.0
        scaled.append((x, y, conf))

    try:
        import cv2
        has_cv2 = True
    except ImportError:
        has_cv2 = False

    for idx, (k1, k2) in enumerate(LIMB_CONNECTIONS):
        if idx >= len(LIMB_COLORS):
            break
        x1, y1, c1 = scaled[k1]
        x2, y2, c2 = scaled[k2]
        if c1 == 0 or c2 == 0:
            continue

        color = LIMB_COLORS[idx]
        limb_color = tuple(int(c * 0.6) for c in color)

        if has_cv2:
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            length = max(1, int(math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)))
            angle = math.degrees(math.atan2(y1 - y2, x1 - x2))
            polygon = cv2.ellipse2Poly(
                (mx, my), (length // 2, stick_width),
                int(angle), 0, 360, 1
            )
            cv2.fillConvexPoly(canvas, polygon, limb_color)
        else:
            import cv2 as _cv2
            _cv2.line(canvas, (x1, y1), (x2, y2), limb_color, stick_width)

    for i, (x, y, conf) in enumerate(scaled):
        if conf == 0:
            continue
        color = LIMB_COLORS[min(i, len(LIMB_COLORS) - 1)]
        if has_cv2:
            import cv2
            cv2.circle(canvas, (x, y), joint_radius, color, thickness=-1)

    return canvas


def save_animation(
    name: str,
    output_dir: str,
    width: int = 512,
    height: int = 512,
    facing: str = "right",
) -> list[str]:
    """Render all frames of an animation and save as PNG files.

    Args:
        name: Animation name (e.g. "walk", "attack")
        output_dir: Directory to save frames
        width: Output image width
        height: Output image height
        facing: "right" or "left" — mirrors pose if left

    Returns:
        List of saved file paths.
    """
    os.makedirs(output_dir, exist_ok=True)

    anim = get_animation(name)
    paths = []
    for i, pose in enumerate(anim["frames"]):
        if facing == "left":
            pose = mirror_pose(pose)
        img = render_pose(pose, width, height)
        fname = f"{name}_{i + 1:03d}.png"
        fpath = os.path.join(output_dir, fname)
        from PIL import Image
        Image.fromarray(img).save(fpath, format="PNG")
        paths.append(fpath)
    return paths


def export_animation_json(name: str, output_path: str) -> str:
    """Export an animation as OpenPose-compatible JSON.

    Format matches ComfyUI/DWPose: people[].pose_keypoints_2d as flat array.
    """
    anim = get_animation(name)
    data = {
        "version": "1.1.0",
        "fps": anim["fps"],
        "frames": [],
    }

    for pose in anim["frames"]:
        keypoints_2d = []
        for kp in pose:
            keypoints_2d.extend([round(kp[0], 4), round(kp[1], 4), kp[2]])
        data["frames"].append({
            "pose_keypoints_2d": keypoints_2d,
        })

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    return output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate pose skeleton images")
    parser.add_argument("action", choices=get_available_animations() + ["list", "render"],
                        help="Animation name or 'list'/'render'")
    parser.add_argument("-o", "--output-dir", default="./pose_skeletons",
                        help="Output directory for skeleton images")
    parser.add_argument("--facing", default="right", choices=["right", "left"],
                        help="Character facing direction")
    parser.add_argument("--width", type=int, default=512, help="Output width")
    parser.add_argument("--height", type=int, default=512, help="Output height")
    args = parser.parse_args()

    if args.action == "list":
        for name in get_available_animations():
            anim = get_animation(name)
            print(f"  {name:<10s} {anim['fps']}fps, {len(anim['frames'])} frames — {anim['description']}")
    else:
        paths = save_animation(args.action, args.output_dir, args.width, args.height, args.facing)
        print(f"Saved {len(paths)} frames:")
        for p in paths:
            print(f"  {p}")
