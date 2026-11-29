import chess
import chess.engine
import csv
import time
from pathlib import Path
from ml_chess.engine import ChessEngine

STOCKFISH_PATH = r"C:\vs code\Python\Chess_Bot\stockfish\stockfish-windows-x86-64-universal.exe"

TOTAL_GAMES = 20
BOT_TIME = 5.0
STOCKFISH_TIME = 5.0
STOCKFISH_SKILL = 5
MAX_MOVES = 250

RESULT_FILE = Path(__file__).resolve().parent / "benchmark_results.csv"


def play_game(stockfish, game_number):
    bot = ChessEngine()
    board = chess.Board()

    bot_color = chess.WHITE if game_number % 2 == 0 else chess.BLACK

    print(f"\nGame {game_number + 1}/{TOTAL_GAMES}")
    print("Bot 2:", "White" if bot_color else "Black")

    start = time.time()

    while not board.is_game_over(claim_draw=True):
        if board.fullmove_number > MAX_MOVES:
            break

        if board.turn == bot_color:
            move = bot.choose_move(
                board,
                depth=8,
                time_limit=BOT_TIME
            )

            if move is None:
                break

            board.push(move)

        else:
            result = stockfish.play(
                board,
                chess.engine.Limit(time=STOCKFISH_TIME)
            )

            if result.move is None:
                break

            board.push(result.move)

    elapsed = time.time() - start
    outcome = board.outcome(claim_draw=True)

    if outcome is None:
        result = "1/2-1/2"
        reason = "Move limit"
    else:
        result = outcome.result()
        reason = outcome.termination.name

    if result == "1/2-1/2":
        bot_result = "Draw"
        points = 0.5
    elif (result == "1-0" and bot_color == chess.WHITE) or \
         (result == "0-1" and bot_color == chess.BLACK):
        bot_result = "Win"
        points = 1
    else:
        bot_result = "Loss"
        points = 0

    print("Result:", bot_result)
    print("Termination:", reason)
    print(f"Time: {elapsed:.1f} seconds")

    return {
        "game": game_number + 1,
        "bot_color": "White" if bot_color else "Black",
        "result": bot_result,
        "points": points,
        "termination": reason,
        "time_seconds": round(elapsed, 2)
    }


def main():
    if not Path(STOCKFISH_PATH).exists():
        print("Stockfish executable not found!")
        print("Edit STOCKFISH_PATH at the top of benchmark.py")
        return

    print("Starting Stockfish...")
    stockfish = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)

    try:
        if "Skill Level" in stockfish.options:
            stockfish.configure({"Skill Level": STOCKFISH_SKILL})

        results = []

        for game in range(TOTAL_GAMES):
            result = play_game(stockfish, game)
            results.append(result)

            with open(RESULT_FILE, "w", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=results[0].keys()
                )
                writer.writeheader()
                writer.writerows(results)

        wins = sum(r["result"] == "Win" for r in results)
        draws = sum(r["result"] == "Draw" for r in results)
        losses = sum(r["result"] == "Loss" for r in results)

        score = sum(r["points"] for r in results)
        percentage = score / TOTAL_GAMES * 100

        print("\n========== BENCHMARK RESULTS ==========")
        print("Games:", TOTAL_GAMES)
        print("Wins:", wins)
        print("Draws:", draws)
        print("Losses:", losses)
        print(f"Score: {score}/{TOTAL_GAMES}")
        print(f"Score percentage: {percentage:.1f}%")
        print("Saved:", RESULT_FILE)

    finally:
        stockfish.quit()


if __name__ == "__main__":
    main()