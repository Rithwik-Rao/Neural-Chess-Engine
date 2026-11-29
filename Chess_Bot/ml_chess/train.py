"""Train Bot 2 NN v2 from Stockfish-labelled positions.csv.

Run from any working directory:
  python train.py

Expected CSV columns: game_id, fen, ply, result, evaluation
The split is performed by game_id to reduce train/test leakage.
"""

from __future__ import annotations

import copy
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from encode import FEATURE_COUNT, encode_board
from model import ChessNetwork


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "processed" / "labeled_positions.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "chess_model_v2.pth"

BATCH_SIZE = 512
MAX_EPOCHS = 40
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 7
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Labelled dataset not found: {DATA_FILE}")

    print(f"Loading: {DATA_FILE}")
    df = pd.read_csv(DATA_FILE)
    required = {"game_id", "fen", "evaluation"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    df["evaluation"] = pd.to_numeric(df["evaluation"], errors="coerce")
    df = df.dropna(subset=["game_id", "fen", "evaluation"]).copy()
    df = df[np.isfinite(df["evaluation"].to_numpy(dtype=np.float64))]
    df.reset_index(drop=True, inplace=True)

    if len(df) < 100:
        raise ValueError(f"Only {len(df)} usable positions found; need more data.")

    X = np.empty((len(df), FEATURE_COUNT), dtype=np.float32)
    print(f"Encoding {len(df):,} positions into {FEATURE_COUNT} features...")

    for i, fen in enumerate(df["fen"].astype(str)):
        try:
            board = chess.Board(fen)
        except ValueError as exc:
            raise ValueError(f"Invalid FEN at CSV row {i + 2}: {fen}") from exc
        X[i] = np.asarray(encode_board(board), dtype=np.float32)

        if (i + 1) % 25000 == 0 or i + 1 == len(df):
            print(f"Encoded {i + 1:,}/{len(df):,}")

    y = df["evaluation"].to_numpy(dtype=np.float32).reshape(-1, 1)
    game_ids = df["game_id"].to_numpy()
    return X, y, game_ids


def split_by_game(X, y, game_ids):
    unique_games = np.unique(game_ids)
    if len(unique_games) < 3:
        raise ValueError("Need at least three distinct games for train/validation/test split.")

    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(unique_games)

    n_games = len(unique_games)
    n_train = max(1, int(n_games * 0.70))
    n_val = max(1, int(n_games * 0.15))

    # Guarantee at least one game for each of the three splits.
    if n_train + n_val >= n_games:
        n_train = n_games - 2
        n_val = 1

    train_games = unique_games[:n_train]
    val_games = unique_games[n_train:n_train + n_val]
    test_games = unique_games[n_train + n_val:]

    train_mask = np.isin(game_ids, train_games)
    val_mask = np.isin(game_ids, val_games)
    test_mask = np.isin(game_ids, test_games)

    print("\nGame-based dataset split:")
    print(f"Training:   {int(train_mask.sum()):,} positions from {len(train_games):,} games")
    print(f"Validation: {int(val_mask.sum()):,} positions from {len(val_games):,} games")
    print(f"Testing:    {int(test_mask.sum()):,} positions from {len(test_games):,} games")

    return (
        X[train_mask], y[train_mask],
        X[val_mask], y[val_mask],
        X[test_mask], y[test_mask],
    )


def make_loader(X, y, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,  # Reliable default on Windows.
        pin_memory=(DEVICE.type == "cuda"),
    )


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_abs_error = 0.0
    total_squared_error = 0.0
    total_count = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(DEVICE, non_blocking=True)
        batch_y = batch_y.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            if training:
                loss.backward()
                optimizer.step()

        errors = predictions.detach() - batch_y
        count = batch_x.size(0)
        total_loss += float(loss.item()) * count
        total_abs_error += float(errors.abs().sum().item())
        total_squared_error += float(errors.square().sum().item())
        total_count += count

    if total_count == 0:
        raise RuntimeError("A data loader was empty.")

    return {
        "loss": total_loss / total_count,
        "mae": total_abs_error / total_count,
        "rmse": (total_squared_error / total_count) ** 0.5,
    }


def main():
    set_seeds()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X, y, game_ids = load_dataset()
    X_train, y_train, X_val, y_val, X_test, y_test = split_by_game(X, y, game_ids)

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val, shuffle=False)
    test_loader = make_loader(X_test, y_test, shuffle=False)

    model = ChessNetwork().to(DEVICE)
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
    )

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    print(f"\nTraining on: {DEVICE}")
    print(model)

    for epoch in range(1, MAX_EPOCHS + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion)
        scheduler.step(val_metrics["loss"])
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train loss {train_metrics['loss']:.4f} | "
            f"Train MAE {train_metrics['mae']:.4f} | "
            f"Val loss {val_metrics['loss']:.4f} | "
            f"Val MAE {val_metrics['mae']:.4f} | "
            f"LR {current_lr:.6g}"
        )

        if val_metrics["loss"] < best_val_loss - 1e-6:
            best_val_loss = val_metrics["loss"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping: validation loss stopped improving.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")

    model.load_state_dict(best_state)
    torch.save(best_state, MODEL_FILE)

    test_metrics = run_epoch(model, test_loader, criterion)

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Test loss:            {test_metrics['loss']:.4f}")
    print(f"Test MAE:             {test_metrics['mae']:.4f} pawns")
    print(f"Test RMSE:            {test_metrics['rmse']:.4f} pawns")
    print(f"Saved model:          {MODEL_FILE}")


if __name__ == "__main__":
    main()
