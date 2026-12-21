import argparse
import os

from model.cnn import build_pneumonia_model, pneumonia_callbacks
from model.loaders.pneumonia import CLASS_WEIGHTS, make_dataset, read_split
from model.runtime import save_history, setup


def parse_args():
    p = argparse.ArgumentParser(description="Train the chest X-ray pneumonia CNN")
    p.add_argument("--data_dir", default="data/chest_xray")
    p.add_argument("--split", default="splits/pneumonia_split.csv")
    p.add_argument("--model_out", default="models/pneumonia.keras")
    p.add_argument("--history_out", default="models/pneumonia_history.json")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--image_size", type=int, default=244)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    setup(args.seed)
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)

    image_size = (args.image_size, args.image_size)
    train_df, val_df, _ = read_split(args.split)
    train_ds = make_dataset(args.data_dir, train_df, image_size, args.batch_size, shuffle=True, seed=args.seed)
    val_ds = make_dataset(args.data_dir, val_df, image_size, args.batch_size)
    weights = CLASS_WEIGHTS
    print(f"Class weights: {weights}")

    model = build_pneumonia_model((*image_size, 1))
    model.summary()
    history = model.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=val_ds,
        callbacks=pneumonia_callbacks(args.model_out),
        class_weight=weights,
    )
    save_history(history, args.history_out)
    print(f"Model saved to {args.model_out}")


if __name__ == "__main__":
    main()
