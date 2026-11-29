"""Terminal interface for playing against the standalone Bot 2 engine."""

import chess

try:
    from .engine import ChessEngine
except ImportError:  # Running directly from inside ml_chess
    from engine import ChessEngine


DEFAULT_DEPTH = 3
DEFAULT_TIME_LIMIT = 5.0


def ask_setting(prompt: str, default, cast):
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        print(f"Invalid value; using {default}.")
        return default


def get_human_move(board: chess.Board):
    while True:
        text = input("Your move (SAN/UCI, 'resign' or 'quit'): ").strip()
        if text.lower() in {"resign", "quit", "exit"}:
            return None

        try:
            # SAN examples: e4, Nf3, O-O, Qxd5
            return board.parse_san(text)
        except ValueError:
            pass

        try:
            # UCI examples: e2e4, g1f3, e7e8q
            move = chess.Move.from_uci(text)
            if move in board.legal_moves:
                return move
        except ValueError:
            pass

        print("Invalid or illegal move. Examples: e4, Nf3, O-O, e2e4")


def print_status(board: chess.Board):
    print("\n" + "=" * 42)
    print(board)
    print("=" * 42)
    print("Turn:", "White" if board.turn == chess.WHITE else "Black")
    if board.move_stack:
        print("Moves:", board.fullmove_number - 1, "full moves played")


def play_game():
    print("\n==========================================")
    print("       BOT 2 — NEURAL NETWORK CHESS")
    print("==========================================")

    side = input("Choose your side: [W]hite or [B]lack: ").strip().lower()
    while side not in {"w", "b"}:
        side = input("Please enter W or B: ").strip().lower()

    human_color = chess.WHITE if side == "w" else chess.BLACK
    depth = ask_setting("Maximum search depth", DEFAULT_DEPTH, int)
    depth = max(1, min(depth, 8))
    time_limit = ask_setting("Maximum thinking time per move (seconds)", DEFAULT_TIME_LIMIT, float)
    time_limit = max(0.25, min(time_limit, 60.0))

    print("\nLoading trained neural network...")
    engine = ChessEngine()
    board = chess.Board()

    print("Bot 2 is ready. Type 'resign' to end the game.\n")

    resigned = False

    while not board.is_game_over(claim_draw=True):
        print_status(board)

        if board.turn == human_color:
            move = get_human_move(board)
            if move is None:
                resigned = True
                break
            san = board.san(move)
            board.push(move)
            print("You played:", san)
        else:
            print("\nBot 2 is thinking...")
            move = engine.choose_move(
                board,
                depth=depth,
                time_limit=time_limit,
            )
            if move is None:
                break

            san = board.san(move)
            board.push(move)
            print("Bot 2 played:", san)
            print(f"Search completed depth: {engine.completed_depth}")
            print(f"Evaluation (Bot 2's POV): {engine.last_score:+.3f} pawns")
            print(f"Search nodes: {engine.nodes}")
            print(f"Quiescence nodes: {engine.qnodes}")
            print(f"Thinking time: {engine.last_time:.2f} seconds")

    print("\n==========================================")
    print("                 GAME OVER")
    print("==========================================")
    print(board)

    if resigned:
        winner = "Black" if human_color == chess.WHITE else "White"
        print(f"You resigned. {winner} wins.")
    else:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            print("Result:", outcome.result())
            print("Reason:", outcome.termination.name.replace("_", " ").title())
        else:
            print("Game ended.")


if __name__ == "__main__":
    play_game()
