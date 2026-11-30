from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch

from encode import FEATURE_COUNT, encode_board
from model import ChessNetwork


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "processed" / "labeled_positions.csv"
MODEL_FILE = BASE_DIR / "models" / "chess_model_v2.pth"
BATCH_SIZE = 512
RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_test_dataframe(df):
    unique_games = np.unique(df["game_id"].to_numpy())
    if len(unique_games) < 3:
        raise ValueError("Need at least three distinct games for test split.")

    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(unique_games)

    n_games = len(unique_games)
    n_train = max(1, int(n_games * 0.70))
    n_val = max(1, int(n_games * 0.15))

    if n_train + n_val >= n_games:
        n_train = n_games - 2
        n_val = 1

    test_games = unique_games[n_train + n_val:]
    return df[df["game_id"].isin(test_games)].reset_index(drop=True)


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_FILE}. Run train.py first."
        )

    df = pd.read_csv(DATA_FILE)
    df["evaluation"] = pd.to_numeric(df["evaluation"], errors="coerce")
    df = df.dropna(subset=["game_id", "fen", "evaluation"]).copy()
    df = df[np.isfinite(df["evaluation"].to_numpy(dtype=np.float64))]
    df.reset_index(drop=True, inplace=True)

    test_df = get_test_dataframe(df)

    if test_df.empty:
        raise ValueError("The test split is empty.")

    print(f"Test positions: {len(test_df):,}")
    print("Side-to-move counts:")
    print(test_df["fen"].str.split().str[1].value_counts())

    model = ChessNetwork().to(DEVICE)
    state = torch.load(MODEL_FILE, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    predictions = np.empty(len(test_df), dtype=np.float32)
    fens = test_df["fen"].astype(str).tolist()

    print("\nPredicting test positions...")

    with torch.inference_mode():
        for start in range(0, len(fens), BATCH_SIZE):
            batch_fens = fens[start:start + BATCH_SIZE]
            features = np.empty(
                (len(batch_fens), FEATURE_COUNT),
                dtype=np.float32
            )

            for i, fen in enumerate(batch_fens):
                features[i] = np.asarray(
                    encode_board(chess.Board(fen)),
                    dtype=np.float32
                )

            x = torch.from_numpy(features).to(DEVICE)
            batch_predictions = model(x).squeeze(1).cpu().numpy()

            predictions[start:start + len(batch_fens)] = batch_predictions

            print(
                f"Processed "
                f"{min(start + len(batch_fens), len(fens)):,}/{len(fens):,}"
            )

    actual = test_df["evaluation"].to_numpy(dtype=np.float32)
    errors = predictions - actual

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    bias = float(np.mean(errors))

    print("\n========== V2 TEST RESULTS ==========")
    print(f"MAE:  {mae:.4f} pawns")
    print(f"RMSE: {rmse:.4f} pawns")
    print(f"Bias: {bias:+.4f} pawns (prediction minus Stockfish)")

    print("\nSample predictions:")

    for i in range(min(12, len(actual))):
        print(
            f"Actual: {actual[i]:+7.3f} | "
            f"Predicted: {predictions[i]:+7.3f} | "
            f"Abs error: {abs(errors[i]):.3f}"
        )


if __name__ == "__main__":
    main()