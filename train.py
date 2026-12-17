import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import swanlab
from sklearn import metrics
from tqdm import tqdm
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from dataset import ToutiaoDataset
from model import MultiClass
from utils import load_config, load_label_map, set_seed, get_device, create_dirs
def build_optimizer(model, config):
    bert_params = list(model.bert.named_parameters())
    fc_params = list(model.fc.named_parameters())
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in bert_params
                if not any(nd in n for nd in no_decay)
            ],
            "lr": config["bert_lr"],
            "weight_decay": config["weight_decay"]
        },
        {
            "params": [
                p for n, p in bert_params
                if any(nd in n for nd in no_decay)
            ],
            "lr": config["bert_lr"],
            "weight_decay": 0.0
        },
        {
            "params": [
                p for n, p in fc_params
                if not any(nd in n for nd in no_decay)
            ],
            "lr": config["fc_lr"],
            "weight_decay": config["weight_decay"]
        },
        {
            "params": [
                p for n, p in fc_params
                if any(nd in n for nd in no_decay)
            ],
            "lr": config["fc_lr"],
            "weight_decay": 0.0
        }
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters)
    return optimizer

@torch.no_grad()
def evaluation(model, data_loader, loss_func, device,
               label_map, valid_or_test="valid"):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    predict_all = []
    labels_all = []

    for batch in data_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["labels"].to(device)
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        loss = loss_func(out, labels)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        predic = torch.argmax(out, dim=1)
        predict_all.extend(predic.cpu().tolist())
        labels_all.extend(labels.cpu().tolist())

    avg_loss = total_loss / total_samples
    class_ids = sorted(label_map["id2label"].keys())
    acc = metrics.accuracy_score(labels_all, predict_all)
    f1 = metrics.f1_score(
        labels_all,
        predict_all,
        labels=class_ids,
        average="macro",
        zero_division=0
    )
    if valid_or_test == "test":
        label_names = [
            label_map["label_names"][label_map["id2label"][idx]]
            for idx in class_ids
        ]
        report = metrics.classification_report(
            labels_all,
            predict_all,
            labels=class_ids,
            target_names=label_names,
            digits=4,
            zero_division=0
        )
        confusion = metrics.confusion_matrix(
            labels_all,
            predict_all,
            labels=class_ids
        )
        return acc, avg_loss, f1, report, confusion
    return acc, avg_loss, f1

def train(model, train_dataloader, valid_dataloader, config,
          device, label_map, checkpoint_dir):
    num_train_optimization_steps = (
        len(train_dataloader) * config["epochs"]
    )
    num_warmup_steps = int(
        num_train_optimization_steps * config["warmup_ratio"]
    )
    optimizer = build_optimizer(model, config)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_train_optimization_steps
    )
    loss_func = nn.CrossEntropyLoss(
        label_smoothing=config["label_smoothing"]
    )
    valid_loss_func = nn.CrossEntropyLoss()
    top_acc = -1.0
    best_epoch = 0
    early_stop_counter = 0
    early_stop_best = -1.0
    save_path = checkpoint_dir / "best_model.pth"

    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        tqdm_bar = tqdm(
            train_dataloader,
            desc=f"Epoch {epoch + 1}/{config['epochs']}"
        )

        for batch in tqdm_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad()

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            loss = loss_func(out, labels)
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=config["max_grad_norm"]
            )
            bert_lr = optimizer.param_groups[0]["lr"]
            fc_lr = optimizer.param_groups[2]["lr"]
            optimizer.step()
            scheduler.step()
            predic = torch.argmax(out, dim=1)
            batch_size = labels.size(0)
            batch_loss = loss.item()
            batch_correct = (predic == labels).sum().item()
            batch_acc = batch_correct / batch_size
            total_loss += batch_loss * batch_size
            total_correct += batch_correct
            total_samples += batch_size

            tqdm_bar.set_postfix(
                loss=f"{batch_loss:.4f}",
                acc=f"{batch_acc:.4f}"
            )

            if config["use_swanlab"]:
                swanlab.log({
                    "Batch/Loss": batch_loss,
                    "Batch/Accuracy": batch_acc,
                    "Learning_Rate/BERT": bert_lr,
                    "Learning_Rate/FC": fc_lr,
                    "Batch/Grad_Norm": grad_norm.item()
                })
        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples

        valid_acc, valid_loss, valid_f1 = evaluation(
            model=model,
            data_loader=valid_dataloader,
            loss_func=valid_loss_func,
            device=device,
            label_map=label_map,
            valid_or_test="valid"
        )

        print(
            f"Epoch: {epoch + 1}/{config['epochs']} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2%} | "
            f"Val Loss: {valid_loss:.4f} | "
            f"Val Acc: {valid_acc:.2%} | "
            f"Val F1: {valid_f1:.4f}"
        )

        if valid_acc > top_acc:
            top_acc = valid_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), save_path)
            print(f"最优模型已保存，验证集准确率：{top_acc:.2%}")

        if config["early_stopping"]:
            if valid_acc > early_stop_best + config["min_delta"]:
                early_stop_best = valid_acc
                early_stop_counter = 0
            else:
                early_stop_counter += 1

        if config["use_swanlab"]:
            swanlab.log({
                "Epoch": epoch + 1,
                "Train/Loss": train_loss,
                "Train/Accuracy": train_acc,
                "Valid/Loss": valid_loss,
                "Valid/Accuracy": valid_acc,
                "Valid/Macro_F1": valid_f1,
                "Valid/Best_Accuracy": top_acc,
                "Early_Stopping/Counter": early_stop_counter
            })

        if config["early_stopping"]:
            if early_stop_counter > 0:
                print(
                    f"Early Stopping: "
                    f"{early_stop_counter}/{config['patience']}"
                )
            if early_stop_counter >= config["patience"]:
                print(f"触发早停机制，训练在第{epoch + 1}轮结束")
                break
    print(f"\n最优模型轮次：第{best_epoch}轮")
    print(f"最优验证集准确率：{top_acc:.2%}")
    return save_path, top_acc, best_epoch

if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parent
    config = load_config(root_dir / "configs" / "bert_config.json")
    set_seed(config["random_seed"])
    device = get_device()
    experiment_name = config["experiment_name"]
    output_config = config.copy()
    output_config["checkpoint_dir"] = str(
        Path(config["checkpoint_dir"]) / experiment_name
    )
    output_config["results_dir"] = str(
        Path(config["results_dir"]) / experiment_name
    )
    checkpoint_dir, results_dir = create_dirs(
        output_config, root_dir
    )
    label_map = load_label_map(
        root_dir / config["label_map_path"]
    )
    model_path = root_dir / config["model_path"]
    tokenizer = BertTokenizer.from_pretrained(model_path)

    train_dataset = ToutiaoDataset(
        file_path=root_dir / config["train_path"],
        tokenizer=tokenizer,
        config=config,
        label2id=label_map["label2id"]
    )

    valid_dataset = ToutiaoDataset(
        file_path=root_dir / config["dev_path"],
        tokenizer=tokenizer,
        config=config,
        label2id=label_map["label2id"]
    )

    test_dataset = ToutiaoDataset(
        file_path=root_dir / config["test_path"],
        tokenizer=tokenizer,
        config=config,
        label2id=label_map["label2id"]
    )

    train_dataloader = train_dataset.get_data_loader(shuffle=True)
    valid_dataloader = valid_dataset.get_data_loader(shuffle=False)
    test_dataloader = test_dataset.get_data_loader(shuffle=False)
    model = MultiClass(
        model_path=model_path,
        num_classes=config["num_labels"],
        dropout=config["dropout"]
    )
    model = model.to(device)

    with open(results_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)

    if config["use_swanlab"]:
        swanlab.init(
            project=config["swanlab_project"],
            experiment_name=experiment_name,
            config=config,
            mode="cloud"
        )
    print(f"计算设备：{device}")
    print(f"训练集样本数量：{len(train_dataset)}")
    print(f"验证集样本数量：{len(valid_dataset)}")
    print(f"测试集样本数量：{len(test_dataset)}")

    save_path, top_acc, best_epoch = train(
        model=model,
        train_dataloader=train_dataloader,
        valid_dataloader=valid_dataloader,
        config=config,
        device=device,
        label_map=label_map,
        checkpoint_dir=checkpoint_dir
    )
    model.load_state_dict(
        torch.load(
            save_path,
            map_location=device,
            weights_only=True
        )
    )
    loss_func = nn.CrossEntropyLoss()

    test_acc, test_loss, test_f1, report, confusion = evaluation(
        model=model,
        data_loader=test_dataloader,
        loss_func=loss_func,
        device=device,
        label_map=label_map,
        valid_or_test="test"
    )
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2%}")
    print(f"Test Macro-F1: {test_f1:.4f}")
    print("\nClassification Report:")
    print(report)

    test_results = {
        "best_epoch": best_epoch,
        "best_valid_accuracy": float(top_acc),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "test_macro_f1": float(test_f1)
    }
    with open(results_dir / "test_results.json",
              "w", encoding="utf-8") as f:
        json.dump(test_results, f, ensure_ascii=False, indent=4)

    with open(results_dir / "classification_report.txt",
              "w", encoding="utf-8") as f:
        f.write(report)

    np.savetxt(
        results_dir / "confusion_matrix.csv",
        confusion,
        fmt="%d",
        delimiter=","
    )

    if config["use_swanlab"]:
        swanlab.log({
            "Best/Epoch": best_epoch,
            "Best/Valid_Accuracy": top_acc,
            "Test/Loss": test_loss,
            "Test/Accuracy": test_acc,
            "Test/Macro_F1": test_f1
        })
        swanlab.finish()