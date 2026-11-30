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


def encode_board(board):
    features = []

    for piece_type, color in PIECE_ORDER:
        occupied = board.pieces(piece_type, color)
        for square in chess.SQUARES:
            features.append(float(square in occupied))

    features.append(float(board.turn == chess.WHITE))

    features.extend([
        float(board.has_kingside_castling_rights(chess.WHITE)),
        float(board.has_queenside_castling_rights(chess.WHITE)),
        float(board.has_kingside_castling_rights(chess.BLACK)),
        float(board.has_queenside_castling_rights(chess.BLACK)),
    ])

    ep_square = board.ep_square
    for square in chess.SQUARES:
        features.append(float(ep_square == square) if ep_square is not None else 0.0)

    features.append(min(board.halfmove_clock, 100) / 100.0)

    if len(features) != FEATURE_COUNT:
        raise RuntimeError(
            f"Encoding error: expected {FEATURE_COUNT} features, got {len(features)}"
        )

    return features