from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import chess
import torch

try:
    from .encode import encode_board
    from .model import ChessNetwork
except ImportError:
    from encode import encode_board
    from model import ChessNetwork


BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "chess_model_v2.pth"

MATE_SCORE = 10_000.0

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20_000,
}


class SearchTimeout(Exception):
    pass


class NeuralEvaluator:

    def __init__(self, model_path: Path = MODEL_FILE, device: Optional[str] = None):

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}"
            )

        if device is None:
            device = "cpu"

        self.device = torch.device(device)

        self.model = ChessNetwork().to(self.device)

        state = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def evaluate_white(self, board: chess.Board) -> float:

        features = encode_board(board)

        x = torch.tensor(
            [features],
            dtype=torch.float32,
            device=self.device
        )

        return float(self.model(x).item())

    def evaluate_side_to_move(self, board: chess.Board) -> float:

        score = self.evaluate_white(board)

        if board.turn == chess.WHITE:
            return score

        return -score


class ChessEngine:

    def __init__(self, model_path: Path = MODEL_FILE, device: Optional[str] = None):

        self.evaluator = NeuralEvaluator(model_path, device)

        self.nodes = 0
        self.qnodes = 0

        self.last_score = 0.0
        self.last_time = 0.0
        self.completed_depth = 0

        self.deadline = float("inf")

        self.killers = []
        self.history = {}

    def _check_time(self):

        if ((self.nodes + self.qnodes) & 255) == 0:

            if time.monotonic() >= self.deadline:
                raise SearchTimeout

    @staticmethod
    def _is_draw(board: chess.Board) -> bool:

        return (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_seventyfive_moves()
            or board.is_fivefold_repetition()
            or board.can_claim_fifty_moves()
            or board.can_claim_threefold_repetition()
        )

    def _terminal_score(self, board: chess.Board, ply: int):

        if board.is_checkmate():
            return -MATE_SCORE + ply

        if self._is_draw(board):
            return 0.0

        return None

    def _move_order_score(
        self,
        board: chess.Board,
        move: chess.Move,
        ply: int,
        preferred_move: Optional[chess.Move] = None
    ) -> int:

        if preferred_move is not None and move == preferred_move:
            return 2_000_000

        score = 0

        if move.promotion:
            score += 1_000_000 + PIECE_VALUES[move.promotion]

        if board.is_capture(move):

            attacker = board.piece_type_at(move.from_square)

            if board.is_en_passant(move):
                victim = chess.PAWN
            else:
                victim = board.piece_type_at(move.to_square)

            if attacker is not None and victim is not None:

                score += (
                    500_000
                    + 10 * PIECE_VALUES[victim]
                    - PIECE_VALUES[attacker]
                )

        if ply < len(self.killers):

            if move == self.killers[ply][0]:
                score += 300_000

            elif move == self.killers[ply][1]:
                score += 200_000

        key = (
            board.turn,
            move.from_square,
            move.to_square
        )

        score += self.history.get(key, 0)

        if board.gives_check(move):
            score += 5_000

        return score

    def _ordered_moves(
        self,
        board: chess.Board,
        ply: int,
        preferred_move: Optional[chess.Move] = None,
        captures_only: bool = False
    ):

        moves = list(board.legal_moves)

        if captures_only:
            moves = [
                move for move in moves
                if board.is_capture(move) or move.promotion
            ]

        moves.sort(
            key=lambda move: self._move_order_score(
                board,
                move,
                ply,
                preferred_move
            ),
            reverse=True
        )

        return moves

    def _remember_quiet_cutoff(
        self,
        board: chess.Board,
        move: chess.Move,
        ply: int,
        depth: int
    ):

        if board.is_capture(move) or move.promotion:
            return

        if ply < len(self.killers):

            if move != self.killers[ply][0]:

                self.killers[ply][1] = self.killers[ply][0]
                self.killers[ply][0] = move

        key = (
            board.turn,
            move.from_square,
            move.to_square
        )

        self.history[key] = min(
            1_000_000,
            self.history.get(key, 0) + depth * depth
        )

    def quiescence(
        self,
        board: chess.Board,
        alpha: float,
        beta: float,
        ply: int = 0,
        qply: int = 0,
        max_qply: int = 8
    ) -> float:

        self.qnodes += 1
        self._check_time()

        terminal = self._terminal_score(board, ply)

        if terminal is not None:
            return terminal

        in_check = board.is_check()

        if qply >= max_qply:

            if not in_check:
                return self.evaluator.evaluate_side_to_move(board)

            moves = self._ordered_moves(board, ply)

            best_score = float("-inf")

            for move in moves:

                board.push(move)

                try:
                    terminal = self._terminal_score(board, ply + 1)

                    if terminal is not None:
                        score = -terminal
                    else:
                        score = self.evaluator.evaluate_side_to_move(board)

                    score = -score

                finally:
                    board.pop()

                best_score = max(best_score, score)

                if best_score >= beta:
                    return best_score

            return best_score

        if not in_check:

            stand_pat = self.evaluator.evaluate_side_to_move(board)

            if stand_pat >= beta:
                return stand_pat

            alpha = max(alpha, stand_pat)

            moves = self._ordered_moves(
                board,
                ply,
                captures_only=True
            )

        else:

            moves = self._ordered_moves(board, ply)

        for move in moves:

            board.push(move)

            try:

                score = -self.quiescence(
                    board,
                    -beta,
                    -alpha,
                    ply + 1,
                    qply + 1,
                    max_qply
                )

            finally:
                board.pop()

            if score >= beta:
                return score

            alpha = max(alpha, score)

        return alpha

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        ply: int = 0,
        preferred_move: Optional[chess.Move] = None
    ) -> float:

        self.nodes += 1
        self._check_time()

        terminal = self._terminal_score(board, ply)

        if terminal is not None:
            return terminal

        if depth <= 0:

            return self.quiescence(
                board,
                alpha,
                beta,
                ply
            )

        best_score = float("-inf")

        moves = self._ordered_moves(
            board,
            ply,
            preferred_move
        )

        for move in moves:

            board.push(move)

            try:

                score = -self._negamax(
                    board,
                    depth - 1,
                    -beta,
                    -alpha,
                    ply + 1
                )

            finally:
                board.pop()

            if score > best_score:
                best_score = score

            if score > alpha:
                alpha = score

            if alpha >= beta:

                self._remember_quiet_cutoff(
                    board,
                    move,
                    ply,
                    depth
                )

                break

        return best_score

    def choose_move(
        self,
        board: chess.Board,
        depth: int = 3,
        time_limit: float = 5.0
    ) -> Optional[chess.Move]:

        if depth < 1:
            raise ValueError("depth must be at least 1")

        if time_limit <= 0:
            raise ValueError("time_limit must be positive")

        legal_moves = list(board.legal_moves)

        if not legal_moves:
            return None

        if board.is_checkmate() or self._is_draw(board):
            return None

        start = time.monotonic()

        self.deadline = start + time_limit

        self.nodes = 0
        self.qnodes = 0
        self.completed_depth = 0

        self.killers = [
            [None, None]
            for _ in range(depth + 16)
        ]

        self.history.clear()

        ordered_root = self._ordered_moves(board, 0)

        best_move = ordered_root[0]

        best_score = self.evaluator.evaluate_side_to_move(board)

        preferred_move = None

        for current_depth in range(1, depth + 1):

            iteration_best_move = None
            iteration_best_score = float("-inf")

            alpha = float("-inf")
            beta = float("inf")

            root_moves = self._ordered_moves(
                board,
                0,
                preferred_move=preferred_move
            )

            try:

                for move in root_moves:

                    self._check_time()

                    board.push(move)

                    try:

                        score = -self._negamax(
                            board,
                            current_depth - 1,
                            -beta,
                            -alpha,
                            ply=1
                        )

                    finally:
                        board.pop()

                    if score > iteration_best_score:

                        iteration_best_score = score
                        iteration_best_move = move

                    alpha = max(alpha, score)

            except SearchTimeout:
                break

            if iteration_best_move is not None:

                best_move = iteration_best_move
                best_score = iteration_best_score

                preferred_move = best_move

                self.completed_depth = current_depth

        self.last_score = best_score
        self.last_time = time.monotonic() - start

        return best_move