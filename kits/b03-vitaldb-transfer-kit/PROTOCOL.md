# GALENOS `B03 ecg-waveform` — Zero-Egress External Transfer Protocol (VitalDB Arrhythmia DB)

- **Track:** `B03 ecg-waveform` (`ecg11_36`, formerly `patch-ecg`)
- **Scope Boundary:** **0 prior VitalDB results claimed.** Zero raw patient waveforms or IDs leave the partner institution. Only code moves to the authorized hospital sandbox; only P7-masked aggregate JSON receipts leave (subject to partner clinical veto `COI-6`).
- **Source Domain Caveats (Explicitly Disclosed):**
  1. `MIMIC-IV-ECG` training & `ECG_SEALED_A` (`12,056` patients) use **resting hospital 10s ECGs** labeled by **automated ECG-cart machine reports** (NOT blinded cardiologist adjudication; NOT ambulatory wearable patches).
  2. Intraoperative VitalDB ECG channels are predominantly **Lead II** whereas the frozen `B03` 1-lead model was trained on **Lead I** (`leadMismatchFlag = true` logged automatically in every output receipt).

## Pre-Registered Boundary Gates (Checked Before Any Performance Claim)
1. **Signal-Quality Fail-Closed `HOLD` Gate (`vitaldb_transfer_kit.py`):** Flatline (`std < 0.02` or `ptp < 0.08`), rail clipping (`> 2%` extreme samples), high-frequency electrocautery/EMG interference (`> 45 Hz` power ratio `> 0.35`), and non-finite/short (`< 9.5s`) windows route to `HOLD` with zero numeric score.
2. **Mandatory Baselines:** Compare frozen `B03` against an age/sex-only baseline on the identical patient-clustered cohort (`2,000`-draw patient bootstrap for real runs).
3. **Care-Setting & Label-Shift Stratification:** Stratify perioperative surgical phase (pre-induction vs intraoperative vs PACU) and report cardiologist-gold vs machine-report disagreement rate separately.
4. **P7 Small-Cell & Complementary Suppression:** Every aggregate cell `0 < n < 10` and its algebraic complements are masked prior to output (`audit_lib/p7_suppression.py`).

## Offline Verification Command (Zero Clinical Data)
```bash
.research-venv/bin/python kits/b03-vitaldb-transfer-kit/vitaldb_transfer_kit.py --synthetic-smoke
.research-venv/bin/python -m unittest tests.test_b03_vitaldb_kit -v
```
