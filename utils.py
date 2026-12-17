import json
import random
from pathlib import Path
import numpy as np
import torch
def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return config

def load_label_map(label_map_path):
    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    label_map["id2label"] = {
        int(idx): label
        for idx, label in label_map["id2label"].items()
    }
    return label_map

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def get_device():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    return device

def create_dirs(config, root_dir):
    checkpoint_dir = Path(root_dir) / config["checkpoint_dir"]
    results_dir = Path(root_dir) / config["results_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir, results_dir