# BinaModel

The computer-vision layer of the **Bina** dental screening system: a multi-model training pipeline that produces a single YOLO26s student model detecting 6 dental conditions on natural-light intraoral photographs. The final model is exported to TFLite FP16 (18 MB) for on-device inference in an Android app.

The system is trained through a **teacher-student self-training pipeline** built around three ideas: (1) train narrow single-condition specialists on class-specific data, (2) run those specialists as a committee to auto-label a pool of unlabeled photos, (3) distill the committee into one unified multi-class model.

---

## Table of contents

1. [Detection classes](#detection-classes)
2. [System architecture](#system-architecture)
3. [Pipeline flow](#pipeline-flow)
4. [Quick start](#quick-start)
5. [Repository layout](#repository-layout)
6. [Configuration](#configuration)
7. [Datasets](#datasets)
8. [The pipeline in detail](#the-pipeline-in-detail)
    - [Phase 1a: dataset normalization](#phase-1a-dataset-normalization)
    - [Phase 1b: HPO (Optuna mini-runs)](#phase-1b-hpo-optuna-mini-runs)
    - [Phase 1c: multi-architecture sweep](#phase-1c-multi-architecture-sweep)
    - [Phase 1d: promotion (per-condition winner)](#phase-1d-promotion-per-condition-winner)
    - [Phase 2a: threshold calibration](#phase-2a-threshold-calibration)
    - [Phase 2b: KPI gate](#phase-2b-kpi-gate)
    - [Phase 3a: pseudo-labeling (ensemble + merge)](#phase-3a-pseudo-labeling-ensemble--merge)
    - [Phase 3b: student dataset assembly](#phase-3b-student-dataset-assembly)
    - [Phase 3c: student training](#phase-3c-student-training)
    - [Phase 4: export + latency benchmark](#phase-4-export--latency-benchmark)
9. [Model output and per-class thresholds](#model-output-and-per-class-thresholds)
10. [Results](#results)
11. [Analyzing your own images](#analyzing-your-own-images)
12. [Adding new data](#adding-new-data)
13. [Deployment](#deployment)
14. [Troubleshooting](#troubleshooting)

---

## Detection classes

The production model detects **5 dental conditions**. A 6th class (`discoloration`) was trained and evaluated but excluded from the deployed output because its measured performance was too low to be usable; the code still trains it for methodological transparency.

| Unified ID | Class            | Hebrew            | Production? |
|:----------:|------------------|-------------------|:-----------:|
| 0          | caries           | עששת              | yes         |
| 1          | gingivitis       | דלקת חניכיים      | yes         |
| 2          | plaque           | פלאק              | yes         |
| 3          | discoloration    | שינוי צבע          | **no**      |
| 4          | ulcer            | אפטות              | yes         |
| 5          | recession        | נסיגת חניכיים      | yes         |

Class IDs are defined in one place: [`UNIFIED_CLASS_IDS` in `src/inference/ensemble.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/ensemble.py#L43-L50) and mirrored in [`src/student/prepare_dataset.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/student/prepare_dataset.py#L46-L50).

---

## System architecture

```mermaid
flowchart TD
    A[9 raw datasets<br/>~32,000 images total] --> B[normalize.py<br/>unified YOLO format]
    B --> C[6 per-condition datasets<br/>data/processed/]
    C --> D[Architecture sweep<br/>yolo26s + frcnn-r50]
    D --> E[Threshold calibration<br/>per-class conf]
    E --> F[KPI gate<br/>mAP + P + R]
    F --> G[Promote winner<br/>per condition]
    G --> H[6 specialists<br/>runs/specialists/]
    H --> I[Ensemble inference on<br/>unlabeled pool]
    I --> J[Cross-model NMS<br/>+ global conf filter]
    J --> K[Pseudo-labeled dataset<br/>data/pseudo_labeled_clean/]
    C --> L[Student dataset<br/>real x2 + pseudo]
    K --> L
    L --> M[yolo26s student<br/>120 epochs, 6 classes]
    M --> N[TFLite FP16 export<br/>Android app]
```

---

## Pipeline flow

Nine phases orchestrated by [`src/pipeline.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/pipeline.py). The comment block at the top of the file lists them ([lines 6-26](https://github.com/vitrobiani/BinaModel/blob/main/src/pipeline.py#L6-L26)):

| Phase | Command                                | Owner file                                                                                                                                     |
|-------|----------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| 1a    | `--phase normalize`                    | [`src/data/normalize.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py)                                             |
| 1b    | `--phase hpo`                          | [`src/train/hpo.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/hpo.py)                                                       |
| 1c    | `--phase sweep`                        | [`src/train/sweep.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/sweep.py)                                                   |
| 1d    | `--phase promote`                      | [`src/train/promote.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/promote.py)                                               |
| 2a    | `--phase validate` (step 1)            | [`src/validation/threshold_finder.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/threshold_finder.py)                   |
| 2b    | `--phase validate` (step 2)            | [`src/validation/kpi_gate.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/kpi_gate.py)                                   |
| 3a    | `--phase pseudo`                       | [`src/inference/ensemble.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/ensemble.py) + [`merge.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/merge.py) |
| 3b    | `--phase student-prepare`              | [`src/student/prepare_dataset.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/student/prepare_dataset.py)                           |
| 3c    | `--phase student`                      | [`phase_student` in `pipeline.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/pipeline.py#L250-L297)                                |
| 4     | `--phase export`                       | [`src/export/onnx_export.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/export/onnx_export.py) + [`latency_benchmark.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/export/latency_benchmark.py) |

Run everything end-to-end:

```bash
python src/pipeline.py --phase all
```

`all` runs the canonical training path (`normalize` -> `train` -> `validate` -> `pseudo` -> `student` -> `export`) and intentionally skips `hpo`, `sweep`, and `promote` because they are heavy and exploratory. Trigger them explicitly.

---

## Quick start

```bash
# 1. Environment
pip install -r requirements.txt

# 2. Put source datasets under BinaDatasets/ (see Datasets section)

# 3. Full end-to-end run (about 24 hours on RTX 4070)
python src/pipeline.py --phase all

# OR: pick a specific phase
python src/pipeline.py --phase normalize
python src/pipeline.py --phase student

# Analyze a single image with trained specialists
python src/inference/analyze.py path/to/dental_photo.jpg
```

---

## Repository layout

<details>
<summary>Click to expand</summary>

```
BinaModel/
├── configs/
│   ├── pipeline.yaml                master configuration
│   └── models/
│       ├── caries.yaml              per-condition dataset config
│       ├── gingivitis.yaml
│       ├── plaque.yaml
│       ├── discoloration.yaml
│       ├── ulcer.yaml
│       └── recession.yaml
│
├── src/
│   ├── pipeline.py                  9-phase orchestrator
│   │
│   ├── data/
│   │   └── normalize.py             9 source datasets -> unified YOLO format
│   │
│   ├── train/
│   │   ├── train_specialist.py      single-specialist training entry
│   │   ├── hpo.py                   Optuna mini-runs
│   │   ├── sweep.py                 multi-arch sweep (subprocess per pair)
│   │   ├── promote.py               per-condition winner selection
│   │   ├── yolo_dataset.py          torch Dataset for FRCNN/DETR adapters
│   │   └── adapters/                arch-agnostic training + inference
│   │       ├── base.py              Prediction dataclass + SpecialistAdapter ABC
│   │       ├── ultralytics_adapter.py
│   │       ├── torchvision_adapter.py    Faster R-CNN R50-FPN
│   │       └── hf_detr_adapter.py        HuggingFace DETR
│   │
│   ├── validation/
│   │   ├── threshold_finder.py      3-tier confidence calibration
│   │   └── kpi_gate.py              pass/fail against target metrics
│   │
│   ├── inference/
│   │   ├── ensemble.py              multi-specialist inference
│   │   ├── merge.py                 cross-model NMS + pseudo-label writing
│   │   └── analyze.py               user-facing analyzer for a single image
│   │
│   ├── student/
│   │   └── prepare_dataset.py       real + pseudo assembly with class remap
│   │
│   └── export/
│       ├── onnx_export.py           ONNX + TFLite export
│       └── latency_benchmark.py     ONNX Runtime latency measurement
│
├── assets/                          committed diagrams and sample images
├── data/                            (gitignored) processed + pseudo-labeled data
├── runs/                            (gitignored) training + inference outputs
├── BinaDatasets/                    (gitignored) raw source datasets
├── viz_pseudo.py                    quick visualizer for pseudo-labels
├── filter_pseudo.py                 optional post-hoc filter for pseudo pool
└── predict_batch.py                 batch inference driver
```

</details>

---

## Configuration

Single source of truth: [`configs/pipeline.yaml`](https://github.com/vitrobiani/BinaModel/blob/main/configs/pipeline.yaml).

<details>
<summary>Key knobs and what they do</summary>

| Section                            | Key                                         | Effect                                                                                                     |
|------------------------------------|---------------------------------------------|------------------------------------------------------------------------------------------------------------|
| `project`                          | `device`                                    | GPU index (`"0"`) or `"cpu"`                                                                               |
| `specialists.<cond>`               | `weight`                                    | Base weight (auto-downloaded by Ultralytics for yolo families)                                             |
| `specialists.<cond>`               | `conf_thresh`                               | Fallback conf if `threshold.json` is missing                                                               |
| `cross_model_iou_threshold`        | scalar                                      | IoU above which cross-condition boxes are deduped (default 0.60)                                           |
| `kpi_gate`                         | `map50_min` / `precision_min` / `recall_min` | Target thresholds for KPI gate (0.85 / 0.95 / 0.60)                                                        |
| `edge_gate`                        | `latency_p50_ms` / `weights_mb`             | Latency + size ceilings for the exported model                                                             |
| `train`                            | `epochs`, `imgsz`, `batch`, `optimizer`, `lr0` | Shared training defaults (overridden per specialist)                                                        |
| `train`                            | `hsv_h/s/v`, `fliplr`, `degrees`, `mosaic`, `copy_paste` | Runtime augmentation. See [Augmentation ablation section] for measured contribution        |
| `student`                          | `weight`, `epochs`                          | Student config (yolo26s, 120 epochs)                                                                       |
| `student`                          | `pseudo_label_min_conf`                     | Second-pass conf floor on merged pseudo-labels (default 0.45)                                              |
| `student`                          | `real_data_weight`                          | Oversample factor for real labels vs pseudo labels (default 2.0)                                           |

</details>

---

## Datasets

The repo consumes 9 source datasets under `BinaDatasets/` (all gitignored) and produces a unified 6-class dataset under `data/student/`.

<details>
<summary>Source dataset summary</summary>

| Dataset                                | Origin                                             | License              | Raw images | Feeds        |
|----------------------------------------|----------------------------------------------------|----------------------|-----------:|--------------|
| Carries_Dataset                        | internal, no README                                | verify with source   | 6,266      | caries       |
| Carries_abrasion_restoration           | AlphaDent public dataset (9 classes)               | verify AlphaDent     | 1,455      | caries       |
| Gingivites_Dataset                     | internal, no README                                | verify with source   | 1,096      | gingivitis   |
| mendeley-dataset-materials_Part_2      | Mendeley Data (IRB-approved, consent forms bundled) | verify Mendeley      | 5,174      | plaque       |
| CALCULUS_Dataset                       | Roboflow (team-owned `binaproj` workspace)         | team-owned           | 304        | plaque       |
| gum_recession_dataset                  | Roboflow (team-owned `binaproj` workspace)         | team-owned           | 42         | recession    |
| Spot                                   | Roboflow user `cards-fhyat/spot-yfdxr`             | MIT                  | 3,136      | recession    |
| big_gum_dataset                        | Roboflow user `bibbbs/gum-detection-merged-dataset-2` | CC BY 4.0         | 1,105      | recession    |
| extensive_dataset                      | 4 sub-datasets (caries, ulcer, discoloration, gingivitis) | verify         | 13,862     | multi        |

Raw total: about 34,000 images. After filtering and merging into 6 unified classes: about 12,900.

</details>

<details>
<summary>Per-class distribution (production 5 + discoloration)</summary>

| Class          | train  | val   | test  | total  | notes                              |
|----------------|-------:|------:|------:|-------:|------------------------------------|
| caries         | 2,932  | 587   | 393   | 3,912  | merged from 3 sources              |
| gingivitis     | 818    | 164   | 111   | 1,093  | merged from 2 sources              |
| plaque         | 4,091  | 819   | 547   | 5,457  | largest class                      |
| ulcer          | 196    | 40    | 27    | 263    | smallest usable class              |
| recession      | ~1,470 | ~294  | ~196  | ~1,961 | merged from 3 sources              |
| **5-class**    | **~9,507** | **~1,904** | **~1,274** | **~12,686** |                          |
| discoloration  | 137    | 28    | 20    | 185    | evaluated, dropped from production |

The unified student dataset (after real+pseudo merge, with real oversampled x2) is **10,603 train / 1,781 val / 1,717 test**.

</details>

<details>
<summary>Where dataset paths are configured</summary>

Per-condition YAMLs at [`configs/models/<condition>.yaml`](https://github.com/vitrobiani/BinaModel/tree/main/configs/models) point Ultralytics at the processed data. The final student dataset YAML is written by [`prepare_student_dataset`](https://github.com/vitrobiani/BinaModel/blob/main/src/student/prepare_dataset.py#L152-L234).

</details>

---

## The pipeline in detail

### Phase 1a: dataset normalization

Every source dataset arrives in a slightly different format (pure YOLO bbox, YOLO polygon, Mendeley's custom 6-value format with tooth-position IDs, multi-class datasets where we only want one class, etc.). [`src/data/normalize.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py) unifies them all.

Key building blocks:

| Helper                                                                                                                                              | Purpose                                                       |
|-----------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| [`polygon_to_bbox_yolo`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L77-L97)                                           | Convert YOLO polygon lines to enclosing bounding boxes         |
| [`convert_mendeley_line`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L99-L119)                                         | Parse Mendeley's `flag cx cy w h tooth_id` format              |
| [`copy_yolo_with_remap`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L121-L197)                                         | Filter and remap class IDs while copying                       |
| [`process_sources`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L436-L508)                                              | Run per-source copy then stratified 70/15/15 split             |
| [`NORMALIZERS`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L878) dispatch table                                        | Wires each condition to its own normalization function         |

Per-condition entry points: [`normalize_caries`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L631), [`normalize_gingivitis`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L686), [`normalize_plaque`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L726), [`normalize_discoloration`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L759), [`normalize_ulcer`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L785), [`normalize_recession`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L811).

### Phase 1b: HPO (Optuna mini-runs)

[`src/train/hpo.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/hpo.py) runs an Optuna RandomSampler search on a 10% subset of the data for 8 epochs per trial. The winning `(lr0, weight_decay, batch)` config is saved to `runs/hpo/<arch>/<cond>_best.json` and auto-consumed by `train_specialist` on the matching pair.

<details>
<summary>Search space and rationale</summary>

```python
lr0          = trial.suggest_float("lr0", 1e-5, 1e-1, log=True)
weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
batch        = trial.suggest_categorical("batch", [4, 8, 16])
```

From [`_train_one_trial`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/hpo.py#L106-L163). Batch is capped at 16 because yolo26x at imgsz=640 OOMs above that on a 4070 12GB.

The subset generator [`make_subset`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/hpo.py#L55-L103) writes a self-contained fractional copy under `data/hpo_subsets/`.

Non-Ultralytics architectures (FRCNN, DETR) skip HPO cleanly via [`_is_ultralytics_arch`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/hpo.py#L180-L186) and fall back to pipeline defaults.

</details>

### Phase 1c: multi-architecture sweep

[`src/train/sweep.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/sweep.py) trains every `(arch, condition)` pair through the full HPO -> train -> threshold -> KPI gate flow. Wired architectures:

```python
ULTRALYTICS_ARCHS = ["yolo26s"]
EXTENDED_ARCHS    = ["frcnn-r50", "detr-r50"]
ALL_ARCHS         = ULTRALYTICS_ARCHS + EXTENDED_ARCHS
```

From [sweep.py lines 71-74](https://github.com/vitrobiani/BinaModel/blob/main/src/train/sweep.py#L71-L74). `yolo26x` and `rtdetr-l` were dropped after profiling (VRAM ceiling / imgsz=1280 requirement); the comments in-place document why.

**Subprocess per pair.** Every `(arch, condition)` pair runs in a fresh Python process spawned by [`_run_pair_subprocess`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/sweep.py#L254-L301). Each pair gets a fresh CUDA context, so a crash in one pair (VRAM fragmentation, adapter bug) doesn't take down the whole multi-day run. Per-pair results are written to `runs/sweep/_pairs/<arch>_<cond>.json` and aggregated into `runs/sweep/results.json` after each pair completes.

<details>
<summary>Per-pair flow</summary>

[`sweep_one`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/sweep.py#L108-L201):

```python
# 1. HPO (may be skipped)
run_hpo(condition, arch=arch, ...)
_release_cuda()

# 2. Full train
ckpt = train_specialist(condition, arch=arch, weight_override=f"{arch}.pt")
_release_cuda()

# 3. Threshold calibration on val
th = find_specialist_threshold(condition, arch=arch)
_release_cuda()

# 4. KPI gate on test
gate = evaluate_specialist(condition, arch=arch)
write_manifest(condition, gate, arch=arch)
```

`_release_cuda` (defined [here](https://github.com/vitrobiani/BinaModel/blob/main/src/train/sweep.py#L85-L102)) forces GC + `torch.cuda.empty_cache()` between sub-steps. Without it, Ultralytics tensors linger on VRAM long enough to OOM the next sub-step on plaque-sized val sets.

</details>

### Phase 1d: promotion (per-condition winner)

[`src/train/promote.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/promote.py) picks the winner per condition from `runs/sweep/results.json`.

Selection logic: [`_select_winner`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/promote.py#L57-L83):

```python
passers = [c for c in candidates if c.get("kpi_passed")]
if passers:
    winner = max(passers, key=lambda c: c["metrics"].get("mAP50", 0.0))
    return winner, "kpi_passed; selected highest mAP50 among passers"

if not force_best:
    return None, "no candidate passed KPI gate (use --force-best to override)"

# Fall back to best mAP50 across trained candidates
...
```

`--force-best` overrides the gate for pipeline smoke-testing. In production this is expected to graduate strict passers only; in this project all 6 specialists ended up promoted via `--force-best` because the KPI thresholds were more aggressive than the data could support.

### Phase 2a: threshold calibration

[`src/validation/threshold_finder.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/threshold_finder.py) finds each specialist's operating confidence via a **3-tier fallback**:

1. **Strict** ([tier 1](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/threshold_finder.py#L246-L260)): smallest conf where `P >= 0.95` AND `R >= 0.60` on val.
2. **Recall-anchored** ([tier 2](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/threshold_finder.py#L262-L285)): strict failed. Pick conf that maximizes precision subject to `R >= 0.60`.
3. **F1-optimal** ([tier 3](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/threshold_finder.py#L287-L305)): even `R >= 0.60` unreachable. Pick conf maximizing `F1 = 2PR/(P+R)`.

The `passed` flag reflects whether tier 1 was reached; a `threshold` value is always written (usable for pseudo-labeling even when the strict gate fails).

<details>
<summary>Why greedy IoU matching, and why chunked RAM management</summary>

`collect_predictions` ([lines 94-148](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/threshold_finder.py#L94-L148)) runs inference at `conf_min=0.001` to get the full PR curve, then greedily matches each prediction against ground-truth (highest-conf first, IoU >= 0.5). To avoid Ultralytics' Results objects piling up in RAM (which OOMs on plaque-sized val sets), inference is broken into `chunk_size=64` batches with an explicit `gc.collect()` between chunks.

</details>

### Phase 2b: KPI gate

[`src/validation/kpi_gate.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/kpi_gate.py). A specialist passes only if **all three** hold on the test set:

```python
TARGET_MAP50     = 0.85
TARGET_PRECISION = 0.95
MIN_RECALL       = 0.60
```

[Definition at lines 49-51](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/kpi_gate.py#L49-L51). The gate composes with the val-side threshold check: `passed = threshold_passed AND map_ok AND prec_ok AND rec_ok` ([line 133](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/kpi_gate.py#L133)). Output goes to `runs/specialists/specialist_<cond>/kpi_gate.json`.

### Phase 3a: pseudo-labeling (ensemble + merge)

Two-file phase.

**[`src/inference/ensemble.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/ensemble.py)** loads each promoted specialist, resolves its calibrated confidence, and produces raw detections per image. Confidence resolution order ([`_load_specialist_info`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/ensemble.py#L58-L125)):

1. `threshold.json["threshold"]` if the strict gate passed
2. `kpi_gate.json["calibrated_conf"]` otherwise
3. `pipeline.yaml` fallback

Every specialist is dispatched through the arch-agnostic adapter interface via [`get_adapter(arch)`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/adapters/__init__.py#L19-L33), so YOLO, FRCNN, and DETR checkpoints all flow through the same code path.

**[`src/inference/merge.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/merge.py)** takes the raw ensemble output and produces final YOLO labels in 4 steps:

```python
# From merge_detections (lines 119-206)
# Step 1: intra-class NMS per condition (IoU 0.45)
after_intra = [nms(cond_dets, iou_threshold=0.45) for cond_dets in by_condition.values()]

# Step 2: cross-model dedup (IoU 0.60 default)
after_cross = cross_model_dedup(after_intra, cross_iou_threshold)

# Step 3: global confidence filter (default 0.45)
final = [d for d in after_cross if d["conf"] >= pseudo_label_min_conf]

# Step 4: write YOLO label file + copy image
```

Cross-model dedup ([`cross_model_dedup`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/merge.py#L74-L105)) only suppresses boxes from **different** conditions, so co-occurring findings (like gingivitis + recession at the same gumline) survive if they don't overlap enough.

The final label retention rate is printed by [`print_merge_report`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/merge.py#L240-L261) with a soft warning if retention drops below 40% or exceeds 85% (either extreme suggests miscalibrated thresholds).

### Phase 3b: student dataset assembly

[`src/student/prepare_dataset.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/student/prepare_dataset.py) merges the per-condition real data with the pseudo pool into `data/student/`.

The critical step is class-ID remapping ([`_rewrite_label_with_class_id`](https://github.com/vitrobiani/BinaModel/blob/main/src/student/prepare_dataset.py#L55-L74)):

```python
def _rewrite_label_with_class_id(src_lbl, dst_lbl, unified_id):
    """Every per-condition specialist writes class_id=0 for its single class.
    The student needs the unified 0..5 mapping. Rewrite on copy."""
    ...
    for line in src_lbl.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        new_parts = [str(unified_id)] + parts[1:5]
        out_lines.append(" ".join(new_parts))
```

Filename prefixing (`<cond>__<orig>.jpg` for real, `pseudo__<orig>.jpg` for auto-labeled) avoids cross-condition collisions when different sources happen to name files identically. Pseudo labels only enter the **train** split; val and test stay real-only for honest evaluation.

### Phase 3c: student training

[`phase_student` in `src/pipeline.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/pipeline.py#L250-L297). Trains a **yolo26s** on the unified 6-class dataset for **120 epochs** at **imgsz=640, batch=16**, inheriting augmentation from `pipeline.yaml`.

<details>
<summary>Why yolo26s (not m or x)</summary>

Documented in the `configs/pipeline.yaml` `student:` block:

- yolo26s = 9.5M params, 22 GFLOPs, ~20MB ONNX. Passes both edge gates comfortably.
- yolo26m failed both edge gates (78MB > 30MB, latency 112ms > 100ms).
- yolo26m was trained separately and produced essentially identical mAP (0.589 vs 0.592). No accuracy justification for shipping the larger model.

</details>

### Phase 4: export + latency benchmark

Two files.

**[`src/export/onnx_export.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/export/onnx_export.py)** wraps Ultralytics' `model.export(format='onnx')` with sensible defaults (opset 12, FP32 for specialists, FP16 for the student). Also runs a TFLite export path for the student. Key entry points: [`export_all_specialists`](https://github.com/vitrobiani/BinaModel/blob/main/src/export/onnx_export.py#L57-L67), [`export_student`](https://github.com/vitrobiani/BinaModel/blob/main/src/export/onnx_export.py#L69).

**[`src/export/latency_benchmark.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/export/latency_benchmark.py)** loads the exported ONNX in ONNX Runtime and measures p50/p95/p99 latency at fixed input shape. Output includes a hardware-gate verdict ([`benchmark`](https://github.com/vitrobiani/BinaModel/blob/main/src/export/latency_benchmark.py#L54-L133)):

```json
{
  "latency_ms": {"p50": 35.7, "p95": 44.8, "p99": 46.9},
  "weights_mb": 18.3,
  "gates": {"latency_p50_<=100.0ms": true, "weights_<=30.0MB": true},
  "passed": true
}
```

---

## Model output and per-class thresholds

The exported TFLite student has NMS baked in. Output tensor shape: `(1, 300, 6)` where each row is `[x1, y1, x2, y2, confidence, class_id]` in model input space (0..640). See the [Android integration README](https://github.com/vitrobiani/BinaModel/blob/main/runs/student/bina_v1/weights/best_saved_model/README.md) for the full deployment guide (that folder is gitignored; the file exists in the export bundle).

Per-class calibrated thresholds from [each specialist's `kpi_gate.json`](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/kpi_gate.py#L54-L157):

| Class          | Threshold | P at threshold | R at threshold | Calibration mode  |
|----------------|:---------:|:--------------:|:--------------:|-------------------|
| plaque         | 0.298     | 0.950          | 0.961          | strict (passed)   |
| caries         | 0.242     | 0.678          | 0.601          | recall_anchored   |
| gingivitis     | 0.437     | 0.694          | 0.609          | recall_anchored   |
| recession      | 0.316     | 0.695          | 0.601          | recall_anchored   |
| ulcer          | 0.913     | 0.886          | 0.608          | recall_anchored   |
| discoloration  | 0.147     | 0.423          | 0.512          | f1_optimal (dropped) |

Ulcer's outlier-high threshold (0.913) compensates for a specialist that over-fires on soft-tissue distractors; the ulcer specialist is the primary source of noise in the pseudo-label pool.

---

## Results

Final student model (yolo26s, 120 epochs, TFLite FP16):

| Metric              | Value  | Notes                                         |
|---------------------|--------|-----------------------------------------------|
| mAP@0.5 (6-class)   | 0.582  | includes discoloration                        |
| mAP@0.5 (5-class)   | 0.679  | production classes only, the headline number  |
| mAP@0.5:0.95        | 0.338  |                                               |
| Precision (overall) | 0.544  |                                               |
| Recall (overall)    | 0.648  |                                               |
| FP16 drift vs PyTorch | 1.7% | mAP dropped from 0.592 to 0.582 on export     |
| Latency p50         | 35.7 ms | ONNX Runtime, CPU, workstation                |
| Model size          | 18.4 MB | TFLite FP16                                   |

Per-class mAP@0.5 on val (TFLite FP16):

| Class          | mAP@0.5 |
|----------------|--------:|
| plaque         | 0.988   |
| gingivitis     | 0.650   |
| recession      | 0.650   |
| ulcer          | 0.628   |
| caries         | 0.479   |
| discoloration  | 0.096   |

<details>
<summary>Training curves and confusion matrix</summary>

![Training curves](assets/student_results.png)
_Loss, precision, recall, and mAP over 120 epochs. Source: `runs/student/bina_v1/results.png`._

![Confusion matrix (normalized)](assets/student_confusion_matrix.png)
_Normalized confusion matrix on the val set. Diagonal is per-class recall; off-diagonal reveals confusion patterns._

![Precision-Recall curve](assets/student_pr_curve.png)
_Per-class PR curves; the area under each is that class's average precision (AP)._

</details>

<details>
<summary>Sample predictions</summary>

![Sample predictions](assets/sample_predictions.jpg)
_Model output on val_batch 0. Boxes are color-coded per condition (see `src/inference/analyze.py:COLORS`)._

</details>

---

## Analyzing your own images

[`src/inference/analyze.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/analyze.py) runs all promoted specialists on one image, a list of images, or a folder, and either displays or saves the annotated output.

```bash
# Single image, opens display window
python src/inference/analyze.py photo.jpg

# Save annotated
python src/inference/analyze.py photo.jpg --output result.jpg

# Whole folder
python src/inference/analyze.py photos/ --output analyzed/

# Restrict to specific specialists (skip broken discoloration)
python src/inference/analyze.py photo.jpg --conditions caries plaque gingivitis ulcer recession

# Tune confidence
python src/inference/analyze.py photo.jpg --conf 0.35
```

Color legend from [`analyze.py:COLORS`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/analyze.py#L43-L50):

| Color   | Class         |
|---------|---------------|
| Red     | caries        |
| Orange  | gingivitis    |
| Yellow  | plaque        |
| Magenta | discoloration |
| Blue    | ulcer         |
| Green   | recession     |

---

## Adding new data

Two paths, depending on scale.

<details>
<summary>Option 1: quick and dirty (single image)</summary>

```bash
# Copy image
cp new_image.jpg data/processed/caries/images/train/

# Write matching YOLO label (class 0 for a specialist dataset)
echo "0 0.45 0.32 0.12 0.08" > data/processed/caries/labels/train/new_image.txt

# Re-train just the affected specialist
python src/pipeline.py --phase train --conditions caries --resume
```

</details>

<details>
<summary>Option 2: new source dataset</summary>

1. Drop it under `BinaDatasets/custom_<condition>/{images,labels}/`.
2. Extend the appropriate `normalize_<condition>()` function in [`src/data/normalize.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py) with a new [`SourceSpec`](https://github.com/vitrobiani/BinaModel/blob/main/src/data/normalize.py#L345-L355) row.
3. Re-run normalization: `python src/data/normalize.py --condition caries`
4. Re-train.

</details>

---

## Deployment

Target platform: **Android app** with on-device inference. The exported bundle in `runs/student/bina_v1/weights/best_saved_model/` contains:

- `best_float16.tflite` (18.4 MB, NMS baked in)
- `labels.txt` (6 class names, one per line)
- `README.md` with Kotlin snippets for letterboxing, buffer preparation, and delegate configuration

Recommended delegate by device tier (from that README):

| Device tier                                        | Delegate     | Expected p50 |
|----------------------------------------------------|--------------|-------------:|
| High-end (Snapdragon 8 Gen 2+, Tensor G3+)         | GPU          | 40-80 ms     |
| Mid-range (Snapdragon 7-series, Dimensity 8000+)   | GPU          | 100-200 ms   |
| Low-end                                             | CPU (4 threads) | 300-800 ms |
| Any NNAPI-capable                                  | NNAPI        | benchmark first |

Android integration must **filter class_id == 3 (discoloration)** because its mAP is too low for production.

---

## Troubleshooting

<details>
<summary>CUDA out of memory during training</summary>

Reduce batch in `configs/pipeline.yaml`:

```yaml
train:
  batch: 8   # or 4
```

Or lower `imgsz` for a specialist. The pipeline also releases CUDA between phases (see [`_release_cuda`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/sweep.py#L85-L102)), so mid-run OOMs typically point at a single phase that needs a smaller batch.

</details>

<details>
<summary>MemoryError inside threshold_finder</summary>

Reduce `chunk_size` in the [`collect_predictions`](https://github.com/vitrobiani/BinaModel/blob/main/src/validation/threshold_finder.py#L94-L148) call from 64 to 32. This bounds peak RAM from accumulated Ultralytics Results objects.

</details>

<details>
<summary>Windows workers=8 crash (WinError 1455)</summary>

Ultralytics defaults to 8 dataloader workers, which on Windows means 8 processes each re-importing torch. This exhausts the pagefile on many machines. The pipeline sets `workers=2` explicitly ([hpo.py](https://github.com/vitrobiani/BinaModel/blob/main/src/train/hpo.py#L142-L144)); mirror that if you invoke Ultralytics directly.

</details>

<details>
<summary>Sweep hangs on rtdetr-l</summary>

Don't. Ultralytics' RTDETR class forces imgsz=1280 which needs about 21 GB of VRAM. On a 4070 12GB it CUDA-pages to system RAM and iter times balloon to 10-80s (vs 0.1s for yolo26s). It was excluded from the sweep for this reason; comments in [`sweep.py`](https://github.com/vitrobiani/BinaModel/blob/main/src/train/sweep.py#L67-L70) document the profiling.

</details>

<details>
<summary>Pseudo-label retention is very low or very high</summary>

[`print_merge_report`](https://github.com/vitrobiani/BinaModel/blob/main/src/inference/merge.py#L240-L261) prints a warning if the merged label count is under 40% or over 85% of raw. Under 40% means your calibrated conf thresholds are too tight (or the ensemble genuinely can't handle your unlabeled pool); over 85% means the model is trigger-happy and you're feeding noise into the student. Tune `specialists.<cond>.conf_thresh` or the calibrated thresholds in `threshold.json`.

</details>
