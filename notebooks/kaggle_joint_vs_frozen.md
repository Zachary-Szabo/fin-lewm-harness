# Kaggle: joint vs frozen encoder

Copy these cells into a Kaggle notebook. No secrets are required. Fill in and commit Zach's predictions in `prereg/joint_vs_frozen.md` **before** the real-data cell.

The download and the runner are pinned to BTCUSDT 5m, 2024-01 through 2024-12. Do not download 2025 months. Do not point `--data` at QQQ, Alpaca, or holdout folders.

## 1. Clone the branch

```python
!git clone https://github.com/Zachary-Szabo/fin-lewm-harness.git
%cd fin-lewm-harness
!git checkout cursor/lewm-joint-vs-frozen-9972
!git log -1 --oneline
!git status --porcelain -- prereg/joint_vs_frozen.md
```

Confirm the preregistration file is committed and that lines 1–5 under "Zach's predictions" are no longer the blank template.

## 2. Install

```python
!pip install -e ".[ml]"
```

## 3. Download BTCUSDT 5m for 2024 only

```python
!python scripts/download_binance.py --symbols BTCUSDT --interval 5m --start 2024-01 --end 2024-12 --out /kaggle/working/binance
```

The monthly files land in `/kaggle/working/binance/BTCUSDT/5m/`. The runner lists those files by name and opens only 2024-01..2024-12.

## 4. Run the comparison

```python
!python scripts/run_joint_vs_frozen.py \
    --data /kaggle/working/binance/BTCUSDT/5m \
    --start 2024-01 --end 2024-12 \
    --seeds 0 1 2 3 4 \
    --epochs 20 --patience 5 --pred-hop 1 \
    --device auto --amp \
    --out /kaggle/working/jvf_out
```

If the run is interrupted, add `--resume` and keep the same `--out`.

Outputs under `/kaggle/working/jvf_out` include `per_seed.csv`, `summary.csv`, `contrasts.csv`, `summary.txt`, `run_args.json`, and per-window prediction files. Checkpoints stay in `A_seed*` and `B_seed*`. If the repo log is not writable, the same results block is written to `/kaggle/working/jvf_out/log_append.md`.

## 5. Save Version

Use Kaggle **Save Version** so the `/kaggle/working` outputs are kept. Copy `summary.txt`, the CSVs, `run_args.json`, and `log_append.md` back to the repo later. Do not commit `*.pt` checkpoints.
