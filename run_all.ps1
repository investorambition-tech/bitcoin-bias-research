# Reproduce the study (PowerShell).
# Long GPU steps are marked; each exact sweep is checkpointed.

$ErrorActionPreference = "Stop"
Set-Location "."
$py = ".\.venv\Scripts\python.exe"

# 1) Frames
& $py REVERSE_LEARNING_STUDY\src\01_build_frame.py
& $py REVERSE_LEARNING_STUDY\src\07_clean_frame.py
& $py REVERSE_LEARNING_STUDY\src\11_build_clean2_frame.py

# 2) Cleaned scans and ML
& $py REVERSE_LEARNING_STUDY\src\08_clean_nonce_scan.py --frame clean2_frame.parquet --weight CleanWeight --tag CLEAN2_NONCE_SCAN.csv
& $py REVERSE_LEARNING_STUDY\src\09_clean_ml.py --frame clean2_frame.parquet --weight CleanWeight --tag CLEAN2_ML_RESULTS.json
& $py REVERSE_LEARNING_STUDY\src\10_clean_pool.py --frame clean2_frame.parquet --weight CleanWeight --tag CLEAN2

# 3) Exact sweeps (GPU, checkpointed; ~10 s per template)
# Initial 56 (first cleaning):
# & $py REVERSE_LEARNING_STUDY\src\03_exact_sweep.py --per-year 4 --frame clean_frame.parquet --tag EXACT_SWEEP_CLEAN.csv
# & $py REVERSE_LEARNING_STUDY\src\06_correct_exact.py --input EXACT_SWEEP_CLEAN.csv --output EXACT_SWEEP_CLEAN_CORRECTED.csv
# 15 (twice cleaning):
# & $py REVERSE_LEARNING_STUDY\src\03_exact_sweep.py --per-year 1 --frame clean2_frame.parquet --tag EXACT_SWEEP_CLEAN2.csv
# 1,000 closure:
# & $py REVERSE_LEARNING_STUDY\src\03_exact_sweep.py --per-year 67 --limit 1000 --frame clean2_frame.parquet --tag EXACT_SWEEP_1000.csv
# 500 2010 replication:
# & $py REVERSE_LEARNING_STUDY\src\03_exact_sweep.py --year 2010 --per-year 500 --limit 500 --frame clean2_frame.parquet --exclude-tag EXACT_SWEEP_1000.csv --tag EXACT_SWEEP_2010_500.csv

# 4) Analysis of the 1,000 and the 2010 replication
& $py REVERSE_LEARNING_STUDY\src\21_analyze_1000.py --input EXACT_SWEEP_1000.csv
& $py REVERSE_LEARNING_STUDY\src\21_analyze_1000.py --input EXACT_SWEEP_2010_500.csv
& $py REVERSE_LEARNING_STUDY\src\22_compare_2010.py

# 5) Class / bit density
# & $py REVERSE_LEARNING_STUDY\src\04_class_density.py --frame clean2_frame.parquet --headers 8
# & $py REVERSE_LEARNING_STUDY\src\05_bit_density.py --frame clean2_frame.parquet --headers 4

# 6) Time, gaps, round/rule, linear hull, z3
& $py REVERSE_LEARNING_STUDY\src\04_temporal.py
& $py REVERSE_LEARNING_STUDY\src\12_gap_tests.py
& $py REVERSE_LEARNING_STUDY\src\13_round_contribution.py --nonces 1048576 --headers 3
& $py REVERSE_LEARNING_STUDY\src\14_rule_search.py --nonces 262144 --perms 100
& $py REVERSE_LEARNING_STUDY\src\16_linear_reduced.py
& $py REVERSE_LEARNING_STUDY\src\23_linear_hull.py

# 6b) cvc5 frontiers (slow; ~12 min total)
& $py REVERSE_LEARNING_STUDY\src\31_cvc5_header_boundary.py --height 733623 --bits 16 --rounds 1 2 3 4 5 6 7 8 --timeout-ms 60000 --tag BACKWARD_CVC5_H733623
& $py REVERSE_LEARNING_STUDY\src\32_cvc5_frontier_v2.py --height 446033 --timeout-ms 60000 --tag BACKWARD_CVC5_FRONTIER_V2
& $py REVERSE_LEARNING_STUDY\src\27_diffusion_boundary.py

# 7) H-B / H-C: solver-density bridge + BCH external replication
& $py REVERSE_LEARNING_STUDY\src\28_solver_density.py
& $py REVERSE_LEARNING_STUDY\src\29_bch_fetch.py
& $py REVERSE_LEARNING_STUDY\src\30_bch_compare.py

# 8) Registry + manifest
& $py REVERSE_LEARNING_STUDY\src\15_registry.py
& $py REVERSE_LEARNING_STUDY\src\24_manifest.py

# 9) Header bias (H-D), network, neural, comprehensive cleaning
# & $py REVERSE_LEARNING_STUDY\src\33_header_bias.py   # slow: cvc5 + 200 x 2^32
& $py REVERSE_LEARNING_STUDY\src\34_network_analysis.py
& $py REVERSE_LEARNING_STUDY\src\35_neural_distinguish.py --n 131072 --samples 100000 --rounds 4 5 6 7 8 --deltas 1 128 65536 --models logreg mlp
& $py REVERSE_LEARNING_STUDY\src\36_causal_cleaning.py
& $py REVERSE_LEARNING_STUDY\src\37_comprehensive_cleaning.py
