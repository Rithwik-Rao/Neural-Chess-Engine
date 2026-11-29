"""Encode a standard chess position into 838 numeric features.

Feature layout:
  0..767   Piece-square occupancy (12 piece/color planes x 64 squares)
  768      Side to move (White=1, Black=0)
  769..772 Castling rights: WK, WQ, BK, BQ
  773..836 En-passant target square (64-way one-hot; all zero if absent)
  837      Halfmove clock, clipped to 100 and divided by 100

This encoding must stay identical between training and inference.
"""

from __future__ import annotations

import chess

FEATURE_COUNT = 838

PIECE_ORDER = [
    (chess.PAWN, chess.WHITE),
    (chess.KNIGHT, chess.WHITE),
    (chess.BISHOP, chess.WHITE),
    (chess.ROOK, chess.WHITE),
    (chess.QUEEN, chess.WHITE),
    (chess.KING, chess.WHITE),
    (chess.PAWN, chess.BLACK),
    (chess.KNIGHT, chess.BLACK),
    (chess.BISHOP, chess.BLACK),
    (chess.ROOK, chess.BLACK),
    (chess.QUEEN, chess.BLACK),
    (chess.KING, chess.BLACK),
]


def encode_board(board: chess.Board) -> list[float]:
    """Return exactly FEATURE_COUNT features for a standard chess board."""
    features: list[float] = []

    # 12 planes x 64 squares = 768 features.
    for piece_type, color in PIECE_ORDER:
        occupied = board.pieces(piece_type, color)
        for square in chess.SQUARES:
            features.append(float(square in occupied))

    # Side to move.
    features.append(float(board.turn == chess.WHITE))

    # Castling rights: white king/queen side, black king/queen side.
    features.extend([
        float(board.has_kingside_castling_rights(chess.WHITE)),
        float(board.has_queenside_castling_rights(chess.WHITE)),
        float(board.has_kingside_castling_rights(chess.BLACK)),
        float(board.has_queenside_castling_rights(chess.BLACK)),
    ])

    # En-passant target square, one-hot encoded.
    ep_square = board.ep_square
    for square in chess.SQUARES:
        features.append(float(ep_square == square) if ep_square is not None else 0.0)

    # Halfmove clock: normalize to [0, 1]. Values above 100 are clipped.
    features.append(min(board.halfmove_clock, 100) / 100.0)

    if len(features) != FEATURE_COUNT:
        raise RuntimeError(
            f"Encoding error: expected {FEATURE_COUNT} features, got {len(features)}"
        )

    return features
