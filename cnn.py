import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)


# แก้ตำแหน่งนี้ได้หากย้ายโฟลเดอร์ข้อมูล
DEFAULT_DATA = (
    r"C:\Users\User\Documents\Codex\2026-09-25\new-chat"
    r"\outputs\aquatic_puffer_300_40_40\dataset"
)

SEED = 42
IMAGE_SIZE = 224
MODEL_NAMES = ["mobilenet_v2", "resnet50"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

THAI_NAMES = {
    "puffer": "ปลาปักเป้า",
    "seahorse": "ม้าน้ำ",
    "shark": "ฉลาม",
    "whale": "วาฬ",
}


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_transform(training=False):
    steps = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]

    # Augmentation เฉพาะ train
    if training:
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.10,
            ),
        ]

    steps += [
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
    return transforms.Compose(steps)


def make_loaders(data_dir, batch_size, device):
    expected = {"train": 300, "val": 40, "test": 40}
    loaders = {}
    mapping = None

    for split, count in expected.items():
        dataset = datasets.ImageFolder(
            str(data_dir / split),
            transform=image_transform(split == "train"),
            loader=load_rgb,
        )

        if mapping is None:
            mapping = dataset.class_to_idx
            if set(mapping) != set(THAI_NAMES):
                raise ValueError(f"ชื่อคลาสไม่ตรงตามที่กำหนด: {mapping}")
        elif dataset.class_to_idx != mapping:
            raise ValueError(f"ลำดับคลาสของ {split} ไม่ตรงกับ train")

        counts = np.bincount(
            dataset.targets, minlength=len(dataset.classes)
        )
        if not np.all(counts == count):
            raise ValueError(
                f"{split}: ต้องมีคลาสละ {count} ภาพ แต่พบ {counts.tolist()}"
            )

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=0,  # เริ่มต้นแบบนี้เพื่อใช้ง่ายบน Windows
            pin_memory=(device.type == "cuda"),
            generator=torch.Generator().manual_seed(SEED),
        )

    return loaders, mapping


def build_model(name, num_classes, pretrained=True):
    # ใช้ ImageNet V1 ทั้งคู่และ preprocessing เดียวกัน
    if name == "mobilenet_v2":
        weights = (
            models.MobileNet_V2_Weights.IMAGENET1K_V1
            if pretrained else None
        )
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(
            model.last_channel, num_classes
        )
    elif name == "resnet50":
        weights = (
            models.ResNet50_Weights.IMAGENET1K_V1
            if pretrained else None
        )
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(name)

    return model


def configure_training(model, name, fine_tune):
    for parameter in model.parameters():
        parameter.requires_grad = False

    if name == "mobilenet_v2":
        modules = [model.classifier]
        if fine_tune:
            modules.append(model.features[-4:])
    else:
        modules = [model.fc]
        if fine_tune:
            modules.append(model.layer4)

    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)

    # ไม่เปลี่ยน running statistics ของ BatchNorm ระหว่าง transfer learning
    if training:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    total_loss = 0.0
    labels_all, probabilities_all = [], []
    criterion = nn.CrossEntropyLoss()

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            labels_all.append(labels.detach().cpu().numpy())
            probabilities_all.append(
                logits.softmax(dim=1).detach().cpu().numpy()
            )

    y_true = np.concatenate(labels_all)
    probabilities = np.concatenate(probabilities_all)
    y_pred = probabilities.argmax(axis=1)

    return {
        "loss": total_loss / len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=list(range(probabilities.shape[1])),
            average="macro",
            zero_division=0,
        ),
        "y_true": y_true,
        "y_pred": y_pred,
        "probabilities": probabilities,
    }


def save_learning_curves(history, folder):
    frame = pd.DataFrame(history)
    frame.to_csv(folder / "history.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(frame["epoch"], frame[f"train_{metric}"], label="Train")
        ax.plot(frame["epoch"], frame[f"val_{metric}"], label="Validation")
        ax.set_title(metric.capitalize())
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(folder / "learning_curves.png", dpi=180)
    plt.close(fig)


def train_one(name, args, output, device):
    set_seed()
    loaders, mapping = make_loaders(
        Path(args.data), args.batch_size, device
    )
    classes = list(mapping)
    folder = output / name
    folder.mkdir()
    checkpoint = folder / "best.pt"

    model = build_model(name, len(classes)).to(device)
    parameters = sum(p.numel() for p in model.parameters())

    best_loss = float("inf")
    history = []
    epoch_number = 0
    started = time.perf_counter()

    stages = [
        ("head", args.head_epochs, 1e-3, False),
        ("fine_tune", args.fine_epochs, 1e-5, True),
    ]

    for stage, epochs, learning_rate, fine_tune in stages:
        # เริ่ม fine-tuning จาก checkpoint ที่ดีที่สุดของรอบแรก
        if fine_tune:
            saved = torch.load(
                checkpoint, map_location="cpu", weights_only=True
            )
            model.load_state_dict(saved["state_dict"])

        configure_training(model, name, fine_tune)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=learning_rate,
            weight_decay=1e-4,
        )

        stage_best = float("inf")
        waiting = 0

        for _ in range(epochs):
            epoch_number += 1
            train_result = run_epoch(
                model, loaders["train"], device, optimizer
            )
            val_result = run_epoch(model, loaders["val"], device)

            history.append({
                "epoch": epoch_number,
                "stage": stage,
                "train_loss": train_result["loss"],
                "val_loss": val_result["loss"],
                "train_accuracy": train_result["accuracy"],
                "val_accuracy": val_result["accuracy"],
                "val_macro_f1": val_result["macro_f1"],
            })

            print(
                f"{name} | {stage} | epoch {epoch_number} "
                f"| train acc {train_result['accuracy']:.3f} "
                f"| val acc {val_result['accuracy']:.3f} "
                f"| val loss {val_result['loss']:.4f}",
                flush=True,
            )

            # เลือก checkpoint จาก validation loss เท่านั้น
            if val_result["loss"] < best_loss:
                best_loss = val_result["loss"]
                torch.save({
                    "architecture": name,
                    "classes": classes,
                    "image_size": IMAGE_SIZE,
                    "mean": MEAN,
                    "std": STD,
                    "epoch": epoch_number,
                    "state_dict": {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    },
                }, checkpoint)

            if val_result["loss"] < stage_best - 1e-4:
                stage_best = val_result["loss"]
                waiting = 0
            else:
                waiting += 1

            if waiting >= args.patience:
                print(f"Early stopping: {stage}", flush=True)
                break

    training_seconds = time.perf_counter() - started
    saved = torch.load(
        checkpoint, map_location="cpu", weights_only=True
    )
    model.load_state_dict(saved["state_dict"])
    val_result = run_epoch(model, loaders["val"], device)

    save_learning_curves(history, folder)
    (folder / "class_indices.json").write_text(
        json.dumps(mapping, indent=2), encoding="utf-8"
    )

    result = {
        "model": name,
        "validation_loss": val_result["loss"],
        "validation_accuracy": val_result["accuracy"],
        "validation_macro_f1": val_result["macro_f1"],
        "training_minutes": training_seconds / 60,
        "parameters": parameters,
        "checkpoint_mb": checkpoint.stat().st_size / (1024 ** 2),
        "best_epoch": saved["epoch"],
        "epochs_run": epoch_number,
    }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def evaluate_test(name, args, output, device):
    folder = output / name
    saved = torch.load(
        folder / "best.pt", map_location="cpu", weights_only=True
    )
    classes = saved["classes"]
    model = build_model(name, len(classes), pretrained=False)
    model.load_state_dict(saved["state_dict"])
    model.to(device)

    loaders, _ = make_loaders(
        Path(args.data), args.batch_size, device
    )
    result = run_epoch(model, loaders["test"], device)

    report = classification_report(
        result["y_true"],
        result["y_pred"],
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        folder / "classification_report.csv"
    )

    matrix = confusion_matrix(
        result["y_true"],
        result["y_pred"],
        labels=list(range(len(classes))),
    )
    pd.DataFrame(
        matrix, index=classes, columns=classes
    ).to_csv(folder / "confusion_matrix.csv")

    display = ConfusionMatrixDisplay(matrix, display_labels=classes)
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"{name}: test set")
    plt.tight_layout()
    plt.savefig(folder / "confusion_matrix.png", dpi=180)
    plt.close()

    predictions = pd.DataFrame({
        "file": [p for p, _ in loaders["test"].dataset.samples],
        "actual": [classes[i] for i in result["y_true"]],
        "predicted": [classes[i] for i in result["y_pred"]],
    })
    for i, label in enumerate(classes):
        predictions[f"probability_{label}"] = result["probabilities"][:, i]
    predictions.to_csv(folder / "test_predictions.csv", index=False)

    return {
        "test_loss": result["loss"],
        "test_accuracy": result["accuracy"],
        "test_macro_f1": result["macro_f1"],
    }


def train_compare(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(
        "Device:",
        torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    )

    output = Path(args.output)
    # ถ้าโฟลเดอร์ชื่อนี้มีอยู่แล้ว ให้เลือกชื่อ run ถัดไปโดยอัตโนมัติ
    if output.exists():
        output_name = output.name
        suffix_start = len(output_name)
        while suffix_start > 0 and output_name[suffix_start - 1].isdigit():
            suffix_start -= 1
        prefix = output_name[:suffix_start]
        number_text = output_name[suffix_start:]
        if number_text:
            run_number = int(number_text)
        else:
            prefix = f"{output_name}_"
            run_number = 0

        while True:
            run_number += 1
            candidate = output.with_name(f"{prefix}{run_number}")
            if not candidate.exists():
                output = candidate
                break
        print(f"โฟลเดอร์เดิมมีอยู่แล้ว จะบันทึกผลรอบนี้ที่: {output}")

    output.mkdir(parents=True, exist_ok=False)

    configuration = {
        **vars(args),
        "seed": SEED,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "image_size": IMAGE_SIZE,
        "pretrained_weights": "IMAGENET1K_V1",
        "selection_metric": "minimum validation loss",
    }
    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )

    results = [
        train_one(name, args, output, device)
        for name in MODEL_NAMES
    ]

    # ตัดสินใจเลือกโมเดลก่อนเปิดดูผล test
    selected = min(results, key=lambda r: r["validation_loss"])
    (output / "selected_model.json").write_text(
        json.dumps({
            "model": selected["model"],
            "criterion": "minimum validation loss",
        }, indent=2),
        encoding="utf-8",
    )

    # ประเมิน test ของทั้งสองโมเดลหลังฝึกเสร็จ
    for result in results:
        result.update(
            evaluate_test(result["model"], args, output, device)
        )

    frame = pd.DataFrame(results)
    frame.to_csv(output / "comparison.csv", index=False)
    print("\n", frame.to_string(index=False))
    print("\nSelected using validation:", selected["model"])
    print("Results saved to:", output.resolve())

    frame.set_index("model")[
        ["validation_accuracy", "test_accuracy", "test_macro_f1"]
    ].plot.bar(figsize=(9, 5), ylim=(0, 1))
    plt.ylabel("Score")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output / "comparison.png", dpi=180)
    plt.close()


def launch_gui(output):
    import gradio as gr

    output = Path(output)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    selection = json.loads(
        (output / "selected_model.json").read_text(encoding="utf-8")
    )
    loaded = {}

    for name in MODEL_NAMES:
        saved = torch.load(
            output / name / "best.pt",
            map_location="cpu",
            weights_only=True,
        )
        model = build_model(
            name, len(saved["classes"]), pretrained=False
        )
        model.load_state_dict(saved["state_dict"])
        model.to(device).eval()
        loaded[name] = (model, saved["classes"])

    def predict(image, model_name):
        if image is None:
            raise gr.Error("กรุณาเลือกภาพก่อน")

        model, classes = loaded[model_name]
        image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = image_transform(False)(image).unsqueeze(0).to(device)

        with torch.inference_mode():
            probabilities = model(tensor).softmax(dim=1)[0].cpu().tolist()

        return {
            THAI_NAMES.get(label, label): probability
            for label, probability in zip(classes, probabilities)
        }

    demo = gr.Interface(
        fn=predict,
        inputs=[
            gr.Image(type="pil", label="อัปโหลดภาพสัตว์น้ำ"),
            gr.Dropdown(
                MODEL_NAMES,
                value=selection["model"],
                label="โมเดล",
            ),
        ],
        outputs=gr.Label(num_top_classes=4, label="ผลการทำนาย"),
        title="จำแนกสัตว์น้ำ 4 ประเภท",
        description=(
            "ฉลาม • วาฬ • ม้าน้ำ • ปลาปักเป้า\n"
            "เปอร์เซ็นต์คือคะแนนของโมเดล ไม่ใช่การรับรองความถูกต้อง "
            "ระบบจะเลือกจาก 4 คลาสนี้ แม้ภาพจะเป็นสิ่งอื่น"
        ),
    )
    # เปิดเฉพาะเครื่องนี้ ไม่สร้างลิงก์สาธารณะ
    demo.launch(
        server_name="127.0.0.1",
        share=False,
        inbrowser=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--output", default="results/run1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--fine-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    if args.gui:
        launch_gui(args.output)
    else:
        if min(
            args.batch_size, args.head_epochs,
            args.fine_epochs, args.patience
        ) < 1:
            parser.error("จำนวน batch, epoch และ patience ต้องมากกว่า 0")
        train_compare(args)


if __name__ == "__main__":
    main()