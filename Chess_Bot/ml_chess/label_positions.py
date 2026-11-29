import chess
import chess.engine
import csv
import time
from pathlib import Path

# Locate project directories
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

# File paths
INPUT_FILE = BASE_DIR / "data" / "processed" / "positions.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "labeled_positions.csv"

STOCKFISH_PATH = PROJECT_DIR / "stockfish" / "stockfish-windows-x86-64-universal.exe"

# Evaluation settings
DEPTH = 12
MAX_POSITIONS = 300000

# Stockfish settings
THREADS = 4
HASH_MB = 256


def label_positions():

    if not INPUT_FILE.exists():
        print("ERROR: positions.csv not found!")
        return

    if not STOCKFISH_PATH.exists():
        print("ERROR: Stockfish executable not found!")
        print("Expected location:", STOCKFISH_PATH)
        return

    print("Starting Stockfish evaluation...")
    print("Depth:", DEPTH)
    print("Input:", INPUT_FILE)

    start_time = time.time()

    engine = chess.engine.SimpleEngine.popen_uci(
        str(STOCKFISH_PATH)
    )

    engine.configure({
        "Threads": THREADS,
        "Hash": HASH_MB
    })

    evaluated = 0

    try:
        with open(INPUT_FILE, "r", newline="", encoding="utf-8") as input_file:

            reader = csv.DictReader(input_file)

            with open(
                OUTPUT_FILE,
                "w",
                newline="",
                encoding="utf-8"
            ) as output_file:

                writer = csv.writer(output_file)

                writer.writerow([
                    "game_id",
                    "fen",
                    "ply",
                    "result",
                    "evaluation"
                ])

                for row in reader:

                    if evaluated >= MAX_POSITIONS:
                        break

                    board = chess.Board(row["fen"])

                    info = engine.analyse(
                        board,
                        chess.engine.Limit(depth=DEPTH)
                    )

                    score = info["score"].pov(chess.WHITE)

                    evaluation = score.score(mate_score=1000) / 100.0

                    writer.writerow([
                        row["game_id"],
                        row["fen"],
                        row["ply"],
                        row["result"],
                        evaluation
                    ])

                    evaluated += 1

                    # Save progress periodically
                    if evaluated % 100 == 0:
                        output_file.flush()

                        elapsed = time.time() - start_time
                        speed = evaluated / elapsed

                        print(
                            f"Evaluated: {evaluated}/{MAX_POSITIONS} | "
                            f"Speed: {speed:.2f} positions/sec"
                        )

    finally:
        engine.quit()

    elapsed = time.time() - start_time

    print("\nEvaluation complete!")
    print("Positions evaluated:", evaluated)
    print("Time taken:", round(elapsed / 60, 2), "minutes")
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    label_positions()