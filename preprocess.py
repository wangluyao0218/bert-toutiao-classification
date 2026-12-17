import json
from pathlib import Path
def read_data(file_path):
    samples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("_!_", 4)
            if len(parts) != 5:
                raise ValueError(f"数据格式错误：{line}")
            label_id = parts[1]
            label_name = parts[2]
            title = parts[3]
            samples.append({
                "text": title,
                "label_id": label_id,
                "label_name": label_name
            })
    return samples

def build_label_map(samples):
    label_names = {}
    for sample in samples:
        label_id = sample["label_id"]
        label_name = sample["label_name"]
        label_names[label_id] = label_name
    labels = sorted(label_names.keys(), key=int)
    label2id = {
        label: idx for idx, label in enumerate(labels)
    }
    id2label = {
        idx: label for label, idx in label2id.items()
    }
    label_names = {
        label: label_names[label] for label in labels
    }
    return {
        "label2id": label2id,
        "id2label": id2label,
        "label_names": label_names
    }

def save_label_map(label_map, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=4)

if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parent
    config_path = root_dir / "configs" / "bert_config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    train_samples = read_data(root_dir / config["train_path"])
    label_map = build_label_map(train_samples)
    if len(label_map["label2id"]) != config["num_labels"]:
        raise ValueError("训练集类别数量与配置文件不一致")
    save_label_map(label_map, root_dir / config["label_map_path"])
    print(f"训练集样本数量：{len(train_samples)}")
    print(f"类别数量：{len(label_map['label2id'])}")
    print("标签映射文件保存成功")