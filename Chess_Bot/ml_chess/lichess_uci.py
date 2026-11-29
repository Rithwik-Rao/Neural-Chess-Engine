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

try:
    from .engine import ChessEngine
except ImportError:
    from engine import ChessEngine


torch.set_num_threads(1)

MAX_SEARCH_DEPTH = 12
MAX_THINK_TIME = 10.0
DEFAULT_THINK_TIME = 5.0


def log_error(message: str) -> None:
    """Write diagnostics to stderr so the UCI output stays clean."""
    print(message, file=sys.stderr, flush=True)


class Bot2UCI:
    def __init__(self):
        self.board = chess.Board()
        self.engine: Optional[ChessEngine] = None
        self.search_thread: Optional[threading.Thread] = None
        self.search_lock = threading.Lock()

    def ensure_engine(self) -> None:
        if self.engine is None:
            log_error("Loading Bot 2 neural network...")
            # CPU is intentional for single-position neural-network inference.
            self.engine = ChessEngine(device="cpu")
            log_error("Bot 2 neural network loaded on CPU.")

    def stop_search(self) -> None:
        """Ask the current search to stop, then wait briefly for its thread."""
        if self.engine is not None and self.search_thread is not None:
            self.engine.deadline = time.monotonic()

        thread = self.search_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        if thread is None or not thread.is_alive():
            self.search_thread = None

    def parse_position(self, tokens: list[str]) -> None:
        if not tokens:
            return

        if tokens[0] == "startpos":
            board = chess.Board()
            move_start = 1
        elif tokens[0] == "fen":
            if len(tokens) < 7:
                raise ValueError("Incomplete FEN in position command")
            fen = " ".join(tokens[1:7])
            board = chess.Board(fen)
            move_start = 7
        else:
            raise ValueError("position must start with startpos or fen")

        if move_start < len(tokens):
            if tokens[move_start] != "moves":
                raise ValueError("Expected 'moves' after position")
            for move_text in tokens[move_start + 1:]:
                move = chess.Move.from_uci(move_text)
                if move not in board.legal_moves:
                    raise ValueError(f"Illegal move in position command: {move_text}")
                board.push(move)

        self.board = board

    @staticmethod
    def calculate_time_limit(tokens: list[str], board: chess.Board) -> float:
        """Allocate a conservative portion of the remaining clock."""
        values = {}
        depth = None
        index = 1

        while index < len(tokens):
            key = tokens[index]
            if key == "depth" and index + 1 < len(tokens):
                try:
                    depth = int(tokens[index + 1])
                except ValueError:
                    pass
                index += 2
            elif key in {"wtime", "btime", "winc", "binc", "movetime", "movestogo"} and index + 1 < len(tokens):
                try:
                    values[key] = int(tokens[index + 1])
                except ValueError:
                    pass
                index += 2
            else:
                index += 1

        if "movetime" in values:
            return max(0.05, min(MAX_THINK_TIME, values["movetime"] / 1000.0 * 0.9))

        side = "w" if board.turn == chess.WHITE else "b"
        remaining = values.get(side + "time")
        increment = values.get(side + "inc", 0)

        if remaining is None:
            return DEFAULT_THINK_TIME

        remaining_seconds = max(0.0, remaining / 1000.0)
        increment_seconds = max(0.0, increment / 1000.0)

        if remaining_seconds <= 0.05:
            return 0.05

        budget = remaining_seconds * 0.025 + increment_seconds * 0.80
        budget = min(budget, MAX_THINK_TIME, remaining_seconds * 0.5)
        return max(0.05, budget)

    def search(self, tokens: list[str], board_snapshot: chess.Board) -> None:
        try:
            self.ensure_engine()
            depth = MAX_SEARCH_DEPTH
            for index, token in enumerate(tokens[:-1]):
                if token == "depth":
                    try:
                        depth = int(tokens[index + 1])
                    except ValueError:
                        pass

            depth = max(1, min(depth, MAX_SEARCH_DEPTH))
            time_limit = self.calculate_time_limit(tokens, board_snapshot)

            move = self.engine.choose_move(
                board_snapshot,
                depth=depth,
                time_limit=time_limit,
            )

            if move is None:
                print("bestmove 0000", flush=True)
                return

            score_cp = int(round(self.engine.last_score * 100))
            elapsed_ms = int(self.engine.last_time * 1000)
            total_nodes = self.engine.nodes + self.engine.qnodes
            print(
                f"info depth {self.engine.completed_depth} score cp {score_cp} "
                f"nodes {total_nodes} time {elapsed_ms}",
                flush=True,
            )
            print(f"bestmove {move.uci()}", flush=True)

        except Exception:
            log_error("Search failed:\n" + traceback.format_exc())
            legal_moves = list(board_snapshot.legal_moves)
            if legal_moves:
                print(f"bestmove {legal_moves[0].uci()}", flush=True)
            else:
                print("bestmove 0000", flush=True)

    def handle(self, line: str) -> bool:
        tokens = line.strip().split()
        if not tokens:
            return True

        command = tokens[0]

        if command == "uci":
            print("id name Bot 2 Neural Chess", flush=True)
            print("id author Bot 2 Project", flush=True)
            print("uciok", flush=True)

        elif command == "isready":
            print("readyok", flush=True)

        elif command == "ucinewgame":
            self.stop_search()
            self.board = chess.Board()

        elif command == "position":
            self.stop_search()
            try:
                self.parse_position(tokens[1:])
            except Exception as exc:
                log_error(f"Could not parse position: {exc}")

        elif command == "go":
            self.stop_search()
            if self.search_thread is not None and self.search_thread.is_alive():
                log_error("Previous search is still running; ignoring new go command.")
                return True
            board_snapshot = self.board.copy(stack=True)
            search_tokens = tokens
            self.search_thread = threading.Thread(
                target=self.search,
                args=(search_tokens, board_snapshot),
                name="Bot2-search",
                daemon=True,
            )
            self.search_thread.start()

        elif command == "stop":
            self.stop_search()

        elif command == "quit":
            self.stop_search()
            return False

        # setoption, ponderhit, and unsupported UCI commands are ignored.
        return True

    def run(self) -> None:
        for line in sys.stdin:
            if not self.handle(line):
                break


def main() -> None:
    Bot2UCI().run()


if __name__ == "__main__":
    main()
