"""Load Bot 2 NN v2 and evaluate a FEN (or the starting position)."""

from __future__ import annotations

import argparse
from pathlib import Path

import chess
import torch

from encode import encode_board
from model import ChessNetwork


BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "chess_model_v2.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model() -> ChessNetwork:
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Train the v2 model first: {MODEL_FILE}")

    model = ChessNetwork().to(DEVICE)
    state = torch.load(MODEL_FILE, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_position(model: ChessNetwork, board: chess.Board) -> float:
    features = encode_board(board)
    x = torch.tensor([features], dtype=torch.float32, device=DEVICE)
    with torch.inference_mode():
        return float(model(x).item())


def main():
    parser = argparse.ArgumentParser(description="Evaluate a chess FEN with Bot 2 NN v2")
    parser.add_argument("--fen", help="FEN string; defaults to the starting position")
    args = parser.parse_args()

    board = chess.Board(args.fen) if args.fen else chess.Board()
    if not board.is_valid():
        raise ValueError("The supplied FEN does not describe a valid chess position.")

    model = load_model()
    score = predict_position(model, board)

    print("Device:", DEVICE)
    print("FEN:", board.fen())
    print(f"Predicted evaluation: {score:+.4f} pawns")
    print("Perspective: White")


if __name__ == "__main__":
    main()
