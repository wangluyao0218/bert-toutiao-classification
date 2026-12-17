import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from preprocess import read_data
class ToutiaoDataset(Dataset):
    def __init__(self, file_path, tokenizer, config, label2id):
        super().__init__()
        self.samples = read_data(file_path)
        self.tokenizer = tokenizer
        self.max_length = config["max_length"]
        self.batch_size = config["batch_size"]
        self.label2id = label2id

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        text = sample["text"]
        label = self.label2id[sample["label_id"]]
        return text, label

    def collate_fn(self, batch):
        texts = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        encoding = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        labels = torch.tensor(labels, dtype=torch.long)

        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "token_type_ids": encoding["token_type_ids"],
            "labels": labels
        }

    def get_data_loader(self, shuffle=False):
        return DataLoader(
            dataset=self,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=0,
            collate_fn=self.collate_fn
        )

if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parent
    with open(root_dir / "configs" / "bert_config.json",
              "r", encoding="utf-8") as f:
        config = json.load(f)

    with open(root_dir / config["label_map_path"],
              "r", encoding="utf-8") as f:
        label_map = json.load(f)
    label2id = label_map["label2id"]
    tokenizer = BertTokenizer.from_pretrained(config["model_path"])
    train_dataset = ToutiaoDataset(
        file_path=root_dir / config["train_path"],
        tokenizer=tokenizer,
        config=config,
        label2id=label2id
    )
    train_loader = train_dataset.get_data_loader(shuffle=True)
    batch = next(iter(train_loader))
    print(f"训练集样本数量：{len(train_dataset)}")
    print(f"Batch数量：{len(train_loader)}")
    for key, value in batch.items():
        print(f"{key}: {value.shape}, {value.dtype}")