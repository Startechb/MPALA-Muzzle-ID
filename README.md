# MPALA: Muzzle Pattern Analysis & Livestock Authentication

**DSA4050 FS26 group project** by Harina Chohan (666983) and Sylvia Njane (669203).

This project identifies individual cattle from photos of their **muzzle**, which works like a fingerprint. It can recognise cows that the model **never saw in training** using only a few enrolment photos, and it flags cows that are not registered as *unknown*.

![poster](poster/poster_preview.png)

## Pipeline
1. **Data.** We annotated 4,994 Mpala photos in Roboflow, with a muzzle box and a cow-ID tag on each. We removed 558 photos marked Null and the cows with fewer than 4 usable photos. That leaves **4,428 photos of 242 cows**.
2. **Leakage-free split.** We split 70/15/15 **by animal ID**, giving 170 / 36 / 36 cows (3,169 / 556 / 703 photos). No cow appears in more than one split.
3. **Detection.** YOLOv5su, trained on the training cows only, finds the muzzle. We crop it with 10% padding and letterbox it to 300×300.
4. **Enhancement.** CLAHE (clip 2.0, 8×8 tiles), then an unsharp mask (σ 1.5).
5. **Embedding.** A ResNet50 or VGG16-BN backbone (ImageNet pre-trained) produces a 128-d L2-normalised embedding. We train it with cross-entropy, weighted cross-entropy and/or batch-hard triplet loss (margin 0.3, P×K = 16×4), using Adam with cosine learning-rate decay for 30 epochs.
6. **Open-set identification.** Each test cow is enrolled from K = 1/3/5 photos, and every other photo is matched by cosine similarity. We report Rank-1/Rank-5, ROC-AUC and EER. Models are chosen on the validation cows only.

## Results (36 unseen test cows, 3 enrolment photos each)
| Exp | Model | Val R-1 | Test R-1 | Test R-5 | ROC-AUC | EER |
|---|---|---|---|---|---|---|
| E1 | ResNet50 + CE | 78.4% | 68.8% | 87.1% | 0.950 | 12.1% |
| E2 | ResNet50 + weighted CE | 77.0% | 68.9% | 87.7% | 0.956 | 10.9% |
| E3 | ResNet50 + WCE + heavy augmentation | 80.7% | 72.8% | 89.0% | 0.955 | 11.1% |
| E5 | ResNet50 + WCE + triplet | 81.5% | 73.8% | 90.2% | 0.962 | 10.9% |
| **E6** | **VGG16-BN + WCE + triplet** | **82.0%** | **77.5%** | **93.0%** | **0.975** | **8.6%** |

E4 (light augmentation) was skipped to stay within the GPU time budget.

- **YOLO muzzle detector (test):** mAP@0.5 0.936 · mAP@0.5:0.95 0.530 · 97.2% of photos detected · mean IoU 0.788
- **Enrolment size (E6):** 1 / 3 / 5 photos → 62.7% / 77.5% / 79.5% Rank-1
- **JPEG compression:** quality 100 / 50 / 25 → 76.8% / 77.1% / 73.1% Rank-1 (861 / 129 / 84 KB per photo)
- **Speed (end to end):** 547 ms per photo on CPU vs 61 ms on GPU

## Repository layout
```
notebooks/01_MPALA_pipeline_Kaggle.ipynb   full pipeline (Kaggle "Save & Run All")
notebooks/01_MPALA_pipeline_Colab.ipynb    same pipeline for Google Colab
notebooks/02_MPALA_Live_Demo.ipynb         Gradio demo (Identify / Enroll), runs on CPU
src/                                       data_splitter, muzzle_preprocess, mpala_models
results/                                   ablation, detection, JPEG, latency CSVs, training histories, figures
demo/                                      trained E6 embedding model, YOLO weights, gallery of 36 test cows, 20 sample photos + answer key
poster/                                    A2 poster figures and the script that makes them
```

## How to run
1. Add your Roboflow key as a secret named **`ROBOFLOW_API_KEY`**: in Kaggle use Add-ons → Secrets; in Colab use the 🔑 Secrets panel. **Never paste the key into the code.**
2. Run `notebooks/01_MPALA_pipeline_*.ipynb` from top to bottom. It downloads the dataset, trains YOLO and runs experiments E1–E6, then writes `MPALA_results_bundle.zip`.
3. For the demo, open `notebooks/02_MPALA_Live_Demo.ipynb`. It uses the files in `demo/` and runs on CPU. The 20 photos in `demo/samples/` have an answer key, and photos 17–20 are cows that are not enrolled, so they should come back as unknown.

The dataset is not included. Download it from the Roboflow project (workspace `mpala-cow-muzzle-dataset`, project `muzzle-annotation-0fzpo`, version 1).
