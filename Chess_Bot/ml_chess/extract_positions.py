import chess
import chess.pgn
import zstandard as zstd
import csv
import io
from pathlib import Path

# Automatically locate the ml_chess directory
BASE_DIR = Path(__file__).resolve().parent

# File paths
INPUT_FILE = BASE_DIR / "data" / "raw" / "games.pgn.zst"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "positions.csv"

# Extraction settings
MAX_POSITIONS = 300000
SAMPLE_EVERY = 4

# Create output directory if it doesn't exist
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


def extract_positions():

    if not INPUT_FILE.exists():
        print("ERROR: Dataset file not found!")
        print("Expected location:", INPUT_FILE)
        return

    position_count = 0
    game_count = 0

    print("Starting extraction...")
    print("Input:", INPUT_FILE)
    print("Output:", OUTPUT_FILE)

    with open(INPUT_FILE, "rb") as compressed_file:

        decompressor = zstd.ZstdDecompressor()

        with decompressor.stream_reader(compressed_file) as reader:

            text_stream = io.TextIOWrapper(
                reader,
                encoding="utf-8",
                errors="replace"
            )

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
                    "result"
                ])

                while position_count < MAX_POSITIONS:

                    game = chess.pgn.read_game(text_stream)

                    if game is None:
                        break

                    game_count += 1

                    board = game.board()
                    result = game.headers.get("Result", "*")

                    sample_offset = game_count % 2

                    for ply, move in enumerate(
                        game.mainline_moves(),
                        start=1
                    ):

                        board.push(move)

                        if ply % SAMPLE_EVERY == sample_offset:

                            writer.writerow([
                                game_count,
                                board.fen(),
                                ply,
                                result
                            ])

                            position_count += 1

                            if position_count >= MAX_POSITIONS:
                                break

                    if game_count % 100 == 0:
                        print(
                            f"Games: {game_count} | "
                            f"Positions: {position_count}"
                        )

    print("\nExtraction complete!")
    print("Games processed:", game_count)
    print("Positions extracted:", position_count)
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    extract_positions()