# Re-run the exhaustive GPU sweeps from scratch (NVIDIA GPU + CUDA + numba.cuda required).
# Run AFTER run_all.ps1 has produced clean_frame.parquet / clean2_frame.parquet.
# Each sweep is checkpointed to results/*.csv; safe to interrupt and resume.
$ErrorActionPreference = "Stop"
Set-Location "."
$py = ".\.venv\Scripts\python.exe"

# 1) First cleaning (56 templates)
& $py src\03_exact_sweep.py --per-year 4 --frame clean_frame.parquet --tag EXACT_SWEEP_CLEAN.csv
& $py src\06_correct_exact.py --input EXACT_SWEEP_CLEAN.csv --output EXACT_SWEEP_CLEAN_CORRECTED.csv

# 2) Twice-cleaned closure (1,000 templates)
& $py src\03_exact_sweep.py --per-year 1 --frame clean2_frame.parquet --tag EXACT_SWEEP_CLEAN2.csv
& $py src\06_correct_exact.py --input EXACT_SWEEP_CLEAN2.csv --output EXACT_SWEEP_CLEAN2_CORRECTED.csv
& $py src\03_exact_sweep.py --per-year 67 --limit 1000 --frame clean2_frame.parquet --tag EXACT_SWEEP_1000.csv

# 2b) 2010 replication (500 templates)
& $py src\03_exact_sweep.py --year 2010 --per-year 500 --limit 500 --frame clean2_frame.parquet --exclude-tag EXACT_SWEEP_1000.csv --tag EXACT_SWEEP_2010_500.csv

# 3) Density scans (CPU/GPU)
& $py src\04_class_density.py --frame clean2_frame.parquet --headers 8
& $py src\05_bit_density.py --frame clean2_frame.parquet --headers 4

# 4) Header-bias slow sweep (cvc5 + 200 x 2^32)
& $py src\33_header_bias.py
