# Final Report Audit Notes (`REPORT_NOTES.md`)

This file documents (1) outdated claims from the Midsem report (`QEQSKE_Rajib_(1).pdf`) corrected in the final report, (2) format document items that could not be fully automated inside the `.docx` generator or require manual verification, (3) inconsistencies observed across `README.md`, Python scripts, and `results/`, and (4) references to be verified and added by the team before final submission.

---

## 1. Outdated Midsem Report Claims and What Replaced Them

| Area | Outdated Midsem Report Claim / State | Verified Final Report Claim & Authoritative Source |
| :--- | :--- | :--- |
| **Report Title Typo** | Midsem cover page read *"Machine-Learning **sand** Software-Observable Side-Channel Leakage in QEQSKE"*. | Corrected to *"Empirical Evaluation of Software-Observable Side-Channel Leakage and ML-KEM Scaling in QEQSKE"*. |
| **Receiver Decryption Leak (~80% vs. ~65%)** | Midsem reported `~80–82%` receiver decryption leakage (`81.86%` on 500-trial `decrypt_it`, `82.18%` in legacy `Tier 1b: Receiver Only`) without recognizing that Python `tracemalloc` was active during timing capture. | Clean uninstrumented 5,000-trial timing places the toy `decrypt_it` leak at **~63.6–65.9%**: Linux `i9-12900K` Recollect `seed=42` (`65.78%` SVM vs. `53.70%` baseline), Linux `seed=1337` (`65.92%` MLP vs. `51.54%`), Apple M2 (`63.65%` GB vs. `53.70%`), and Apple M2 Alice-Bob clean `Tier 1b` (`65.29%` SVM vs. `53.70%`). Active `tracemalloc` creates an **observer effect**, slowing decryption `~11.9–12.2x` and inflating classifier accuracy to **83.99–86.44%** (`R^2` from `+0.18–0.23` to `+0.70–0.77`). Sources: `results/decrypt_leak_5000_linux_i9_recollect.json`, `results/decrypt_leak_5000_linux_i9_seed1337.json`, `results/decrypt_leak_5000_mac_arm64.json`, `results/stress_test_traces_5000.json`. |
| **Magnitude of Toy Leak** | Midsem lacked an isolated microsecond-scale latency shift on uninstrumented 5,000-trial runs. | Quantified explicitly as a **1.70 us median shift** (`73.46 us` vs. `71.76 us`, mean shift `+1.68 us`) on `72.54 us` overall median decryption latency (`~2.3%` relative shift) in `results/decrypt_traces_5000_linux_i9_recollect.json`. |
| **Permutation Test Floor Footnote** | Midsem Table 5.14 footnote stated *"200 permutations (`p = (C+1)/51`)"* — mixing 200 permutations with a 50-permutation denominator (`1/51 = 0.0196`). | Standardized to 200 permutations with `p = (C + 1) / (N + 1)` and floor `< 1/201 (0.0050)` across `env_metadata.py`, `stress_test_traces.py`, `attack_c_decrypt_5000.py`, and `attack_c_mlkem_decrypt_5000.py`. |
| **Root Cause & Constant-Time Mitigation** | Midsem had not isolated why `decrypt_it` leaked or evaluated a mitigated implementation. | Added `attack_c_decrypt_hypothesis.py` (`results/decrypt_hypothesis_ct.json`) proving CPython's cheaper `*0` vs. `*+/-1` multiply path in `mat_mult_mod` (`+8.42 / +8.98 us` over 40 calls) plus signed `% q64` trend in naive NumPy (`rho = +0.3393`). Implemented `decrypt_it_constant_time` (`qeqske_core.py`), reducing leakage to **53.56% vs. 53.70% baseline** (`p = 0.7065`, all regression `R^2 < 0`, `results/decrypt_ct_leak_5000.json`), reported conservatively as **no detectable leakage at our resolution**. |
| **Localhost TCP RTT & `Tier 1c` Channel Audit** | Midsem tested only local 500-trial `tracemalloc` traces without live socket RTT or zero-column key diagnostics. | Added 5,000-trial clean `Tier 1d` (TCP Orig `55.67%`, `p < 1/201`) vs. `Tier 1e` (TCP CT `53.92%`, `p = 0.0995`) in `results/stress_test_traces_5000.json`, plus `Tier 1c` audit showing `119/5,000 (2.38%)` all-zero-column keys explain most channel variance while `ct_entropy_approx` retains `r = +0.1125` (`p = 3.25e-15`) (`results/tier1c_zero_column_analysis.json`). |
| **Scaling to ML-KEM-512 (`n=256`) & Calibrated Null Bounds** | Midsem tested only toy `n=4` QEQSKE (`kyber-py` comparison was 300 trials on `key_gen()`). | Evaluated 5,000-trial `kyber-py ML-KEM-512` (`Standard` `q=3329` and `QEQSKE-Variant` with per-key NTT `q`) at `seed=42` and `seed=1337`, finding `|rho| <= 0.0335` (detrended) and accuracy at baseline (`51.03–52.52%`) because NTT `s_hat` is dense (`0.04–0.17/512` zeros vs. `~160/512` in `s`). Calibrated with dual-host graded positive controls (`5.0 us` floor on Linux `i9-12900K` under `powersave` vs. `2.0 us` on Apple M2). |
| **Scope Framing (RNG Tests & Fault Injection)** | Midsem grouped Attacks A/B near side-channel RQs and listed Attack D (fault injection) as pending future phase. | Explicitly distinguishes Attacks A and B as **randomness-source quality tests**, moves algebraic (`attack_e_*`), CCA (`attack_d_*`), and modulo-bias (`attack_g_*`) checks to **Appendix B**, and excludes fault injection as out of scope. |

---

## 2. Format Document Items That Could Not Be Automated or Require Manual Action

1. **Physical Binding & Printing Specifications (`Report_Format.docx`):**
   - Hard black binding with golden lettering on the cover, 4 cm margins on the cover sheet, spine embossing (*Project Report Title*, *2026*), and executive bond paper apply to physical printing/binding and cannot be enforced inside a digital `.docx` file beyond configuring matching cover page geometry (4.0 cm margins on all four sides, 24 pt uppercase Times New Roman title) and interior A4 geometry (Top 3.0 cm, Bottom 3.0 cm, Left 4.0 cm, Right 2.0 cm, Times New Roman 12 pt, 1.5 line spacing).
2. **Updating Word Native Fields (TOC / List of Tables / List of Figures):**
   - Both native Word XML field codes (`TOC \o "1-3"`, `TOC \h \z \c "Table"`, `TOC \h \z \c "Figure"`) with `dirty="true"` and `<w:updateFields w:val="true"/>` AND fallback pre-formatted static tables/entries are included. However, **Microsoft Word / LibreOffice Writer is not installed on the build host**, so LibreOffice could not pre-render the dynamic page numbers inside the `.docx` XML. When opening `CSD493_Final_Report_QEQSKE.docx` in Microsoft Word for printing/PDF export, right-click the Table of Contents / List of Tables / List of Figures and select **Update Field -> Update entire table** (or confirm the prompt on open) so Word populates exact rendered page numbers.
3. **Signatures & Date/Place:**
   - Signature lines for the three team members (Declaration Sheet) and for Prof. Rajib Mall and the Head of Department (Certificate Page) are left blank for physical signing/stamping.
4. **Estimated vs. Rendered Page Counts:**
   - Because neither Microsoft Word nor LibreOffice headless PDF export (`soffice`) is installed in this environment, the section-by-section page counts reported for review are deterministic layout estimates based on A4 printable height, 12 pt Times New Roman 1.5 spacing, exact table row heights, and 300 DPI embedded figure dimensions, starting every chapter and front-matter unit on an explicit page break.

---

## 3. Inconsistencies Found Between `README.md`, Scripts, and `results/`

1. **Inferred vs. Runtime Environment Metadata (`results/decrypt_leak_5000.json` and older macOS JSONs):**
   - `results/decrypt_leak_5000.json` (`65.25%` MLP) and `results/decrypt_traces_5000.json` do not contain a runtime-recorded CPU governor (`provenance_note` absent in raw traces, added after collection per user note and `PAPER_OUTLINE.md`; older macOS files such as `results/attack_a_level1_full_stats.json`, `results/attack_c_progressive_difficulty.json`, `results/attack_c_ram_cache.json`, and `results/stress_test_traces.json` carry explicit `"provenance_note": "Backfilled from results/reproducibility.json recorded on the original macOS arm64 host."`). Meanwhile, `results/decrypt_leak_5000_linux_i9_recollect.json` and `seed1337` files record runtime environment metadata, though existing Linux files collected prior to the `env_metadata.py` governor update omit `cpu_governor` (later verified and logged in `results/reproduce_all_fast_log.json` and `results/mlkem512_detrend_comparison.json` as `powersave` / `intel_pstate`).
2. **Legacy `results/full_run.log` vs. Current Repository State:**
   - `results/full_run.log` reflects an early September 11 run in which `attack_c_ram_sidechannel.py` and `attack_c_cache_sidechannel.py` failed (`No such file`), `attack_c_timing_groundwork.py` used only 5 trials (`r = 0.8617`), `attack_a_distinguisher.py` ran on 256 samples, `attack_b_entropy_leakage.py` ran on 177 windows (`ratio = 0.958`), and `attack_c_progressive_difficulty.py` reported `margin = -2.3 pts` on `s[0][0]` exact value. Those scripts now exist and current JSON results (`results/attack_a_level1_full_stats.json`, `results/attack_c_ram_cache.json`, `results/attack_c_progressive_difficulty.json`, `output.txt`) supersede `full_run.log`.
3. **Stale `"PENDING"` Footer in `output.txt`:**
   - `output.txt` (generated during an earlier `Large_Scale_Run_Script.py` run before the 5,000-trial clean `decrypt_it`, mitigation, TCP RTT, and `n=256` ML-KEM work) still ends with `"PENDING: Attack D fault injection - next to build; Defense mechanisms; Scale to real Kyber n=256"`. In the final repository state, `decrypt_it_constant_time` and `n=256` ML-KEM-512 scaling are complete, while fault injection is excluded as out of scope and hardware power/EM profiling remains future work.
4. **Legacy 500-Trial `stress_test_traces.json` vs. Clean 5,000-Trial `stress_test_traces_5000.json`:**
   - Both files coexist in `results/`. `stress_test_traces.json` used `tracemalloc` during capture (`Tier 1b` = `82.18%` GB), whereas `stress_test_traces_5000.json` separated clean timing capture (`Tier 1b` = `65.29%` SVM) and added localhost TCP RTT (`Tier 1d`/`1e`). `attack_c_full_stats.json` still retains legacy 500-trial `decrypt_sidechannel_*` (`81.86%`) and `sc_ml_*` (`82.18%`) keys alongside newer clean evaluations.
5. **`attack_e_lll_lattice.py` Docstring vs. Actual Result vs. `<1 ms` Recovery Framing:**
   - The docstring/banner in `attack_e_lll_lattice.py` claims *"Full secret key recovery, 100% success rate, ~1 ms per key"*, whereas `README.md` Section 3.4 notes that the naive `2n`-dimensional `q`-ary LLL construction without Kannan embedding yielded **`0/200` (`0%`) at `~92 ms/key`**, while exact `<1 ms` toy recovery comes from `break_poc.py` (`200/200` in `0.343 ms/key`) and `attack_e_algebraic_lwe.py` (`300/300` in `0.178 ms/key`, logged in `results/break_poc_and_algebraic_lwe.json`).
6. **`attack_c_leaky_vs_clean.json` Plot Path Mismatch:**
   - `results/attack_c_leaky_vs_clean.json` references `"plots": {"png": "results/graded_leak_threshold.png", "svg": "results/graded_leak_threshold.svg"}`, but only `results/graded_leak_threshold.svg` exists in `results/` (no `.png` copy is tracked in `results/`).
7. **Default `unbiased=False` in `qeqske_core.py` vs. `attack_g_modulo_bias.py`:**
   - `qeqske_core.py` implements `get_random_unbiased()` and `key_gen(..., unbiased=False)`, retaining biased `call_qrng() % q` as the default so `attack_g_modulo_bias.py` can evaluate legacy behavior unless `unbiased=True` is explicitly passed.
8. **Minor Rounding Differences Between Summary Markdowns and Raw Floats (`README.md` / `PAPER_OUTLINE.md` vs. JSONs):**
   - Example 1: `results/decrypt_leak_5000_linux_i9_recollect.json` has `SVM (RBF)` clean accuracy `65.778%` (rounded to `65.78%`) and `tracemalloc` 2-feat vs. 4-feat slightly differing (`83.99%` `SVM (RBF)` in `4feat` vs. `84.01%` `SVM (RBF)` in `2feat`).
   - Example 2: `results/mlkem512_positive_control_5000_linux_i9.json` raw `0 us` delay median is `2084.84 us` (`PAPER_OUTLINE.md` / `README.md` write `2084.8 us` or `2084.84 us`), `dt` at `5 us` is `+4.005 us` (rounded `+4.01 us`).
   - Example 3: Earlier `PAPER_OUTLINE.md` / `README.md` edits synced `mlkem512_detrend_comparison.json` values after `reproduce_all.py --mode fast` regenerated `SVM (RBF)` Raw `52.12%` (`0.52118`) and Rolling-Median `p = 0.3234`.
9. **`qrng_combined.txt` Size and Legacy `run_full_suite.py` Subset:**
   - `qrng_combined.txt` holds `1,106,944` `uint16` draws (`qrng_handler.py` reports `dataset_size = 1,106,944`), whereas `attack_c_timing_groundwork.py` / `run_full_suite.py` use smaller subsets or smaller trial counts compared to the 5,000-trial standalone harnesses.

---

## 4. Bibliography Integration & Remaining Verification Note

The previously unverified citations have now been cross-checked against official publication records and integrated directly into the 24-entry IEEE References section of `CSD493_Final_Report_QEQSKE.docx` (strictly ordered by first appearance `[1]–[24]`):

- **B. Phipson & G. K. Smyth (2010)** — *Statistical Applications in Genetics and Molecular Biology*, vol. 9, no. 1, Art. no. 39, doi: 10.2202/1544-6115.1585 (supports `p = (C + 1) / (N + 1)` and `< 1/201` permutation floor).
- **D. J. Bernstein et al. (2024/2025)** — *KyberSlash: Exploiting secret-dependent division timings in Kyber implementations*, IACR ePrint `2024/1049` / *IACR TCHES* 2025(2).
- **F. Pedregosa et al. (2011)** — *Scikit-learn: Machine Learning in Python*, *JMLR*, vol. 12, pp. 2825–2830.
- **T. Chen & C. Guestrin (2016)** — *XGBoost: A Scalable Tree Boosting System*, *Proc. ACM SIGKDD (KDD '16)*, pp. 785–794, doi: 10.1145/2939672.2939785.
- **C. R. Harris et al. (2020)** — *Array programming with NumPy*, *Nature*, vol. 585, pp. 357–362.
- **T. Symul, S. M. Assad, & P. K. Lam (2011)** — *Real time demonstration of high bitrate quantum random number generation with coherent laser light*, *Appl. Phys. Lett.*, vol. 98, no. 23, Art. no. 231103.
- **Python Software Foundation (`tracemalloc` & CPython `Objects/longobject.c`)** — Python 3 official documentation.
- **M. Ghosh, Ramesh, N. Dey, P. Kaushal, & A. Chakrabarti — *"Quantum Enabled Quantum Safe Key Exchange (QEQSKE)"*** *(HCL Software specification referenced in `qeqske_core.py`)* — Included in References with a note; **only remaining action for the team** is confirming whether an internal HCL technical report number, patent filing, or external publication venue/year should be substituted prior to archival binding.

