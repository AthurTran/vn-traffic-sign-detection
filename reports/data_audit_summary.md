# Data Audit & Cleaning Report

## 1. Key Findings & Remediation
- **Class Fragmentation Fixed:** Merged `329` raw classes into `51` canonical QCVN 41:2019 classes.
- **Annotation Format Unified:** Converted `1496` polygon annotations and `313` bounding boxes into `1808` normalized YOLO bounding boxes.
- **Exact Duplicates Removed:** `1` exact duplicate images removed (`1` cross-split exact leak groups in raw split).
- **Near-Duplicate Leakage Prevented:** Detected `147` near-duplicate clusters (`437` images, `83` raw cross-split leak clusters) and assigned each cluster atomically to a single split.

## 2. Clean Dataset Split (Group-Stratified)
- **Train:** 1255 images
- **Valid:** 271 images
- **Test:** 189 images
- **Total:** 1715 images, 1808 bounding boxes

## 3. Bounding Box Scale Distribution
- **large (>=2.25% area):** 1601 (88.6%)
- **small (<0.25% area):** 26 (1.4%)
- **medium (0.25%-2.25%):** 181 (10.0%)

## 4. Rarest 10 Classes (Long-Tail Monitoring)
- `p222`: total=23 (train=16, valid=4, test=3)
- `p136`: total=22 (train=16, valid=3, test=3)
- `p103b`: total=21 (train=16, valid=3, test=2)
- `p101`: total=19 (train=13, valid=4, test=2)
- `p203a`: total=15 (train=11, valid=2, test=2)
- `p131a`: total=13 (train=9, valid=2, test=2)
- `p128`: total=10 (train=7, valid=2, test=1)
- `p211`: total=9 (train=6, valid=2, test=1)
- `p110b`: total=5 (train=3, valid=1, test=1)
- `p209`: total=3 (train=1, valid=1, test=1)
