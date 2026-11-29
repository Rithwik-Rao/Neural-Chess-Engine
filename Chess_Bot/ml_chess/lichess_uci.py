"""UCI adapter for the standalone Bot 2 neural-network chess engine.

Place this file beside engine.py, encode.py, model.py, and the models/ folder.
The Lichess bot bridge launches this script as a UCI engine.
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from typing import Optional

import chess
import torch

from engine import ChessEngine

# The network is small and is queried one position at a time.
torch.set_num_threads(1)

MAX_SEARCH_DEPTH = 12
MAX_THINK_TIME = 10.0
DEFAULT_THINK_TIME = 5.0


def uci_print(message: str) -> None:
    """All protocol output must go to stdout, one line at a time."""
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def log_error(message: str) -> None:
    """Diagnostics go to stderr so they cannot corrupt the UCI protocol."""
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


class Bot2UCI:
    def __init__(self) -> None:
        self.board = chess.Board()
        self.engine: Optional[ChessEngine] = None
        self.search_thread: Optional[threading.Thread] = None
        self.search_lock = threading.Lock()

    def ensure_engine(self) -> None:
        if self.engine is None:
            log_error("Loading Bot 2 neural network...")
            self.engine = ChessEngine()
            log_error("Bot 2 neural network loaded.")

    def stop_search(self) -> None:
        thread = self.search_thread
        if thread is not None and thread.is_alive():
            if self.engine is not None:
                # ChessEngine checks its deadline periodically during search.
                self.engine.deadline = time.monotonic()
            thread.join(timeout=3.0)
        self.search_thread = None

    @staticmethod
    def parse_position(tokens: list[str]) -> chess.Board:
        if len(tokens) < 2:
            raise ValueError("position command is missing its position")

        if tokens[1] == "startpos":
            board = chess.Board()
            moves_index = 2
        elif tokens[1] == "fen":
            try:
                moves_index = tokens.index("moves", 2)
                fen_tokens = tokens[2:moves_index]
            except ValueError:
                fen_tokens = tokens[2:]
                moves_index = len(tokens)
            if len(fen_tokens) != 6:
                raise ValueError("FEN must contain six fields")
            board = chess.Board(" ".join(fen_tokens))
        else:
            raise ValueError("position must use startpos or fen")

        if moves_index < len(tokens) and tokens[moves_index] == "moves":
            for uci_move in tokens[moves_index + 1:]:
                board.push_uci(uci_move)

        return board

    @staticmethod
    def calculate_time_limit(tokens: list[str], board: chess.Board) -> float:
        """Derive a conservative per-move budget from UCI clock values."""
        values: dict[str, int] = {}
        i = 1
        while i < len(tokens):
            key = tokens[i]
            if key in {"wtime", "btime", "winc", "binc", "movetime", "depth", "movestogo"}:
                if i + 1 < len(tokens):
                    try:
                        values[key] = int(tokens[i + 1])
                    except ValueError:
                        pass
                    i += 2
                    continue
            i += 1

        if "movetime" in values:
            return max(0.10, min(MAX_THINK_TIME, values["movetime"] / 1000.0 * 0.90))

        remaining_key = "wtime" if board.turn == chess.WHITE else "btime"
        increment_key = "winc" if board.turn == chess.WHITE else "binc"

        if remaining_key in values:
            remaining = max(0.0, values[remaining_key] / 1000.0)
            increment = max(0.0, values.get(increment_key, 0) / 1000.0)
            # Keep reserve for network latency and the next moves.
            budget = remaining * 0.05 + increment * 0.80
            return max(0.10, min(MAX_THINK_TIME, budget, max(0.10, remaining * 0.5)))

        return DEFAULT_THINK_TIME

    def search(self, board_snapshot: chess.Board, tokens: list[str]) -> None:
        try:
            self.ensure_engine()
            assert self.engine is not None

            requested_depth = MAX_SEARCH_DEPTH
            for i, token in enumerate(tokens[:-1]):
                if token == "depth":
                    try:
                        requested_depth = int(tokens[i + 1])
                    except ValueError:
                        pass
            requested_depth = max(1, min(MAX_SEARCH_DEPTH, requested_depth))

            time_limit = self.calculate_time_limit(tokens, board_snapshot)
            move = self.engine.choose_move(
                board_snapshot,
                depth=requested_depth,
                time_limit=time_limit,
            )

            if move is None:
                uci_print("bestmove 0000")
                return

            # Optional UCI info line; score is from side-to-move perspective.
            score_cp = int(self.engine.last_score * 100)
            elapsed_ms = int(self.engine.last_time * 1000)
            uci_print(
                f"info depth {self.engine.completed_depth} score cp {score_cp} "
                f"nodes {self.engine.nodes + self.engine.qnodes} time {elapsed_ms}"
            )
            uci_print(f"bestmove {move.uci()}")

        except Exception as exc:  # Keep the protocol alive and log details separately.
            log_error(f"Bot 2 search error: {exc}")
            log_error(traceback.format_exc())
            legal_moves = list(board_snapshot.legal_moves)
            if legal_moves:
                uci_print(f"bestmove {legal_moves[0].uci()}")
            else:
                uci_print("bestmove 0000")

    def handle(self, line: str) -> bool:
        tokens = line.strip().split()
        if not tokens:
            return True

        command = tokens[0]

        if command == "uci":
            uci_print("id name Bot2 Neural Network")
            uci_print("id author Student Chess ML Project")
            uci_print("uciok")

        elif command == "isready":
            try:
                self.ensure_engine()
                uci_print("readyok")
            except Exception as exc:
                log_error(f"Could not load Bot 2: {exc}")
                uci_print("readyok")

        elif command == "ucinewgame":
            self.stop_search()
            self.board = chess.Board()

        elif command == "position":
            self.stop_search()
            try:
                self.board = self.parse_position(tokens)
            except Exception as exc:
                log_error(f"Invalid position command: {exc}")

        elif command == "go":
            self.stop_search()
            snapshot = self.board.copy(stack=True)
            self.search_thread = threading.Thread(
                target=self.search,
                args=(snapshot, tokens),
                daemon=True,
            )
            self.search_thread.start()

        elif command == "stop":
            self.stop_search()

        elif command == "quit":
            self.stop_search()
            return False

        # setoption, ponderhit, and debug commands are safely ignored.
        return True

    def run(self) -> None:
        for line in sys.stdin:
            if not self.handle(line):
                break
        self.stop_search()


if __name__ == "__main__":
    Bot2UCI().run()