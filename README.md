# Neural-Chess-Engine

# Excluded Large Files & External Dependencies

To keep this repository lightweight and within GitHub's 100 MB per-file limit, large training datasets and third-party engine files are excluded via `.gitignore`. Follow the steps below to restore the required local files before running data preprocessing or training.

## Expected Directory Structure

```text
Neural-Chess-Engine/
└── Chess_Bot/
    ├── ml_chess/
    │   └── data/
    │       └── raw/
    │           └── games.pgn.zst      <-- Download from Lichess Database
    └── stockfish/                     <-- Download/clone official Stockfish
```

---

## 1. Training Dataset (`games.pgn.zst`)

* **Excluded Path:** `Chess_Bot/ml_chess/data/raw/games.pgn.zst`
* **Why it's excluded:** The compressed PGN archive exceeds GitHub's 100 MB single-file upload limit (~191 MB).

### How to Restore
1. Visit the [Lichess Open Database](https://database.lichess.org/).
2. Download any monthly **Standard Rated Games** archive (`.pgn.zst` format).
3. Create the directory `Chess_Bot/ml_chess/data/raw/` if it does not already exist.
4. Move the downloaded file into that folder and rename it to `games.pgn.zst`.

---

## 2. Stockfish Engine (`stockfish/`)

* **Excluded Path:** `Chess_Bot/stockfish/`
* **Why it's excluded:** Stockfish is a large third-party C++ codebase/binary kept out of version control to avoid repository bloat and keep the project focused on the neural engine source code.

### How to Restore
Choose either option depending on whether you need the prebuilt binary or the full source:

* **Prebuilt Binary (Fastest):** Download the latest release for your OS from the [Official Stockfish Downloads](https://stockfishchess.org/download/) page and extract it into `Chess_Bot/stockfish/`.
* **Source Code:** Clone the official repository directly into `Chess_Bot/`:
  ```bash
  git clone [https://github.com/official-stockfish/Stockfish.git](https://github.com/official-stockfish/Stockfish.git) Chess_Bot/stockfish
  ```
