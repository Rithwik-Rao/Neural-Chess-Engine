import csv
import multiprocessing
import os
import time
from multiprocessing.util import Finalize
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait

import chess
import chess.engine


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "positions.csv"

# IMPORTANT:
# Use a new file so existing depth-12 labels are not mixed with
# the new depth-14 labels.
OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" / "labeled_positions.csv"
)

STOCKFISH_PATH = (
    PROJECT_DIR / "stockfish" /
    "stockfish-windows-x86-64-universal.exe"
)


# ============================================================
# 2. LABELING SETTINGS
# ============================================================

DEPTH = 14
MAX_POSITIONS = 5_000_000

WORKERS = 10
THREADS_PER_WORKER = 1
HASH_MB_PER_WORKER = 256

# Each task contains this many positions. Workers keep one
# Stockfish process alive and reuse it across batches.
BATCH_SIZE = 20
MAX_IN_FLIGHT = WORKERS * 2

SAVE_EVERY = 100
PROGRESS_EVERY = 1_000
ENGINE_TIMEOUT = 60

OUTPUT_HEADER = ["game_id", "fen", "ply", "result", "evaluation"]
REQUIRED_INPUT_COLUMNS = ["game_id", "fen", "ply", "result"]


# ============================================================
# 3. WORKER-LOCAL STATE
# ============================================================

_WORKER_ENGINE = None
_STOP_EVENT = None
_WORKER_FINALIZER = None


def _close_worker_engine():
    """Close the Stockfish process owned by this worker."""
    global _WORKER_ENGINE

    if _WORKER_ENGINE is not None:
        try:
            _WORKER_ENGINE.quit()
        except Exception:
            try:
                _WORKER_ENGINE.close()
            except Exception:
                pass
        finally:
            _WORKER_ENGINE = None


def _initialize_worker(stockfish_path, threads, hash_mb, stop_event):
    """Start one persistent, single-threaded Stockfish per worker."""
    global _WORKER_ENGINE, _STOP_EVENT, _WORKER_FINALIZER

    _STOP_EVENT = stop_event

    _WORKER_ENGINE = chess.engine.SimpleEngine.popen_uci(
        stockfish_path,
        timeout=ENGINE_TIMEOUT,
    )

    _WORKER_ENGINE.configure({
        "Threads": threads,
        "Hash": hash_mb,
    })

    # multiprocessing's Finalize is designed for child-process cleanup.
    _WORKER_FINALIZER = Finalize(
        None,
        _close_worker_engine,
        exitpriority=10,
    )


# ============================================================
# 4. WORKER TASK
# ============================================================

def _evaluate_batch(task):
    """Evaluate one batch and return only rows actually completed."""
    batch_start, records = task
    output_rows = []

    if _WORKER_ENGINE is None:
        raise RuntimeError("Worker Stockfish engine was not initialized.")

    for offset, record in enumerate(records):
        # Ctrl+C sets this shared event. Finish the current Stockfish
        # search, then stop before starting another position.
        if _STOP_EVENT.is_set():
            break

        game_id, fen, ply, result = record
        input_position = batch_start + offset + 1

        try:
            board = chess.Board(fen)

            info = _WORKER_ENGINE.analyse(
                board,
                chess.engine.Limit(depth=DEPTH),
                info=chess.engine.INFO_SCORE,
            )

            if "score" not in info:
                raise RuntimeError("Stockfish returned no score.")

            score = info["score"].pov(chess.WHITE)
            evaluation = score.score(mate_score=1000) / 100.0

            output_rows.append([
                game_id,
                fen,
                ply,
                result,
                evaluation,
            ])

        except Exception as exc:
            raise RuntimeError(
                f"Failed to evaluate input position {input_position} "
                f"(game_id={game_id!r}, ply={ply!r})."
            ) from exc

    return batch_start, len(records), output_rows


# ============================================================
# 5. OUTPUT / RESUME HELPERS
# ============================================================

def get_progress():
    """Return (number_of_labeled_rows, whether_output_has_header)."""
    if not OUTPUT_FILE.exists() or OUTPUT_FILE.stat().st_size == 0:
        return 0, False

    with open(OUTPUT_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader, None)

        if header != OUTPUT_HEADER:
            raise RuntimeError(
                f"Unexpected header in {OUTPUT_FILE.name}. "
                "Do not reuse an output file with a different format."
            )

        completed = sum(1 for _ in reader)

    return completed, True


def durable_flush(output_file):
    """Flush Python and OS buffers so a pause leaves a usable checkpoint."""
    output_file.flush()
    os.fsync(output_file.fileno())


def read_next_batch(reader, start_index):
    """Read the next input batch, stopping at MAX_POSITIONS or EOF."""
    records = []
    limit = min(BATCH_SIZE, MAX_POSITIONS - start_index)

    for _ in range(limit):
        row = next(reader, None)
        if row is None:
            break

        missing = [
            column for column in REQUIRED_INPUT_COLUMNS
            if column not in row
        ]
        if missing:
            raise RuntimeError(
                "Input CSV is missing required columns: "
                + ", ".join(missing)
            )

        records.append((
            row["game_id"],
            row["fen"],
            row["ply"],
            row["result"],
        ))

    if not records:
        return None

    return start_index, records


# ============================================================
# 6. MULTIPROCESSING LABELING / PAUSE SUPPORT
# ============================================================

def label_remaining_positions(reader, writer, output_file, completed):
    """Label positions in parallel, committing results in input order."""
    context = multiprocessing.get_context("spawn")
    stop_event = context.Event()

    executor = ProcessPoolExecutor(
        max_workers=WORKERS,
        mp_context=context,
        initializer=_initialize_worker,
        initargs=(
            str(STOCKFISH_PATH),
            THREADS_PER_WORKER,
            HASH_MB_PER_WORKER,
            stop_event,
        ),
    )

    # Future -> (batch start index, expected batch size)
    pending = {}

    # Batch start index -> (expected batch size, evaluated output rows)
    ready = {}

    next_input_index = completed
    next_commit_index = completed
    total_labeled = completed
    rows_since_save = 0
    next_progress_mark = (
        (total_labeled // PROGRESS_EVERY) + 1
    ) * PROGRESS_EVERY

    run_start = time.perf_counter()
    paused = False
    failure = None

    def commit_contiguous_results():
        """Write only the continuous prefix, preserving input CSV order."""
        nonlocal next_commit_index
        nonlocal total_labeled
        nonlocal rows_since_save
        nonlocal next_progress_mark

        while next_commit_index in ready:
            expected_count, output_rows = ready.pop(next_commit_index)

            if len(output_rows) > expected_count:
                raise RuntimeError("Worker returned more rows than requested.")

            for output_row in output_rows:
                writer.writerow(output_row)

            written = len(output_rows)
            next_commit_index += written
            total_labeled += written
            rows_since_save += written

            if rows_since_save >= SAVE_EVERY:
                durable_flush(output_file)
                rows_since_save = 0

            if total_labeled >= next_progress_mark:
                elapsed = max(time.perf_counter() - run_start, 1e-9)
                new_positions = total_labeled - completed
                speed = new_positions / elapsed
                print(
                    f"Labeled: {total_labeled:,}/{MAX_POSITIONS:,} | "
                    f"Speed: {speed:.2f} positions/sec",
                    flush=True,
                )
                next_progress_mark = (
                    (total_labeled // PROGRESS_EVERY) + 1
                ) * PROGRESS_EVERY

            # A partial batch means pause was requested. Do not commit
            # later batches because that would create a gap in the CSV.
            if written < expected_count:
                return True

        return False

    def collect_finished_futures(done_futures):
        for future in done_futures:
            batch_start, expected_count = pending.pop(future)
            result_start, result_expected, output_rows = future.result()

            if result_start != batch_start or result_expected != expected_count:
                raise RuntimeError("Worker returned mismatched batch metadata.")

            ready[batch_start] = (expected_count, output_rows)

        partial_batch_seen = commit_contiguous_results()
        return partial_batch_seen

    try:
        input_exhausted = False

        while pending or not input_exhausted:
            # Keep a bounded number of tasks in flight. This prevents
            # loading millions of FEN records into memory.
            while (
                not input_exhausted
                and len(pending) < MAX_IN_FLIGHT
                and next_input_index < MAX_POSITIONS
            ):
                batch = read_next_batch(reader, next_input_index)

                if batch is None:
                    input_exhausted = True
                    break

                batch_start, records = batch
                future = executor.submit(_evaluate_batch, batch)
                pending[future] = (batch_start, len(records))
                next_input_index += len(records)

            if next_input_index >= MAX_POSITIONS:
                input_exhausted = True

            if not pending:
                break

            done, _ = wait(
                pending,
                return_when=FIRST_COMPLETED,
            )

            partial_batch_seen = collect_finished_futures(done)

            if partial_batch_seen:
                # This can only happen after a stop request.
                paused = True
                break

    except KeyboardInterrupt:
        paused = True
        stop_event.set()
        print(
            "\nPause requested. Workers will finish their current "
            "position and stop...",
            flush=True,
        )

    except Exception as exc:
        failure = exc
        stop_event.set()
        print(
            f"\nERROR: {exc}\nStopping workers and saving completed progress...",
            flush=True,
        )

    # On pause/error, let submitted tasks notice the stop event and return.
    # Results are committed only if they extend the continuous input prefix.
    if paused or failure is not None:
        stop_event.set()

        while pending:
            done, _ = wait(
                pending,
                return_when=FIRST_COMPLETED,
            )

            try:
                collect_finished_futures(done)
            except Exception as exc:
                if failure is None:
                    failure = exc
                stop_event.set()

    executor.shutdown(wait=True, cancel_futures=False)
    durable_flush(output_file)

    return total_labeled, paused, failure


# ============================================================
# 7. MAIN
# ============================================================

def label_positions():
    if not INPUT_FILE.exists():
        print("ERROR: positions.csv not found!")
        print("Expected location:", INPUT_FILE)
        return

    if not STOCKFISH_PATH.exists():
        print("ERROR: Stockfish executable not found!")
        print("Expected location:", STOCKFISH_PATH)
        return

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    try:
        completed, output_has_header = get_progress()
    except Exception as exc:
        print("ERROR reading output progress:", exc)
        return

    if completed > MAX_POSITIONS:
        print(
            f"Output already contains {completed:,} rows, "
            f"which exceeds MAX_POSITIONS={MAX_POSITIONS:,}."
        )
        return

    if completed >= MAX_POSITIONS:
        print("All requested positions have already been labeled!")
        print("Output:", OUTPUT_FILE)
        return

    print("=" * 65)
    print("STOCKFISH PARALLEL POSITION LABELING")
    print("=" * 65)
    print("Stockfish:", STOCKFISH_PATH)
    print("Depth:", DEPTH)
    print("Workers:", WORKERS)
    print("Threads per worker:", THREADS_PER_WORKER)
    print("Hash per worker:", HASH_MB_PER_WORKER, "MB")
    print("Total configured Hash:", WORKERS * HASH_MB_PER_WORKER, "MB")
    print("Analysis info: INFO_SCORE")
    print("Previously labeled:", f"{completed:,}")
    print("Remaining:", f"{MAX_POSITIONS - completed:,}")
    print("Output:", OUTPUT_FILE)
    print("\nPress Ctrl+C to pause safely. Run again to resume.")

    input_mode = "r"
    output_mode = "a" if output_has_header else "w"

    total_labeled = completed
    paused = False
    failure = None
    run_start = time.perf_counter()

    try:
        with open(
            INPUT_FILE,
            input_mode,
            newline="",
            encoding="utf-8-sig",
        ) as input_file:
            reader = csv.DictReader(input_file)

            missing_columns = [
                column for column in REQUIRED_INPUT_COLUMNS
                if not reader.fieldnames or column not in reader.fieldnames
            ]
            if missing_columns:
                raise RuntimeError(
                    "Input CSV is missing required columns: "
                    + ", ".join(missing_columns)
                )

            # Resume by skipping exactly the number of rows already
            # committed to the output CSV.
            for skipped in range(completed):
                if next(reader, None) is None:
                    raise RuntimeError(
                        "Output has more labeled rows than the input file. "
                        "Do not change positions.csv between pause/resume runs."
                    )

            with open(
                OUTPUT_FILE,
                output_mode,
                newline="",
                encoding="utf-8",
            ) as output_file:
                writer = csv.writer(output_file)

                if not output_has_header:
                    writer.writerow(OUTPUT_HEADER)
                    durable_flush(output_file)

                total_labeled, paused, failure = label_remaining_positions(
                    reader,
                    writer,
                    output_file,
                    completed,
                )

    except KeyboardInterrupt:
        # Covers Ctrl+C while opening/reading files, outside the worker loop.
        paused = True
        print("\nPause requested. Any committed output remains resumable.")

    except Exception as exc:
        failure = exc
        print("\nLABELING ERROR:", repr(exc))

    elapsed = time.perf_counter() - run_start
    new_positions = total_labeled - completed

    print("\n" + "=" * 65)
    if failure is not None:
        print("LABELING STOPPED DUE TO AN ERROR")
    elif paused:
        print("LABELING PAUSED")
    else:
        print("LABELING FINISHED")

    print("Total positions labeled:", f"{total_labeled:,}")
    print("New positions this run:", f"{new_positions:,}")
    print("Time this run:", round(elapsed / 60, 2), "minutes")

    if elapsed > 0 and new_positions:
        print(
            "Average speed this run:",
            round(new_positions / elapsed, 2),
            "positions/sec",
        )

    print("Saved to:", OUTPUT_FILE)

    if paused:
        print("Run this script again to resume from the saved row count.")
    elif total_labeled >= MAX_POSITIONS:
        print("All requested positions have been labeled.")

    if failure is not None:
        print("Fix the error before resuming.")

    print("=" * 65)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    label_positions()
