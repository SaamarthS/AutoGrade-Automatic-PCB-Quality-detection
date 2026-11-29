# AutoGrade · PCB Quality Inspector

AutoGrade inspects a photograph of a printed circuit board, marks suspected defects, and assigns the board a quality grade. Built as an RV College of Engineering experiential learning project in 2025–26, it combines a local YOLO detector for surface defects with an optional Groq vision model for solder joints.

**[Open the Streamlit inspector](https://autogradepcb.streamlit.app/)**

## Inspect a board

1. Upload a JPG or PNG, or use **Capture PCB** to take a photo. The app checks image sharpness. Optional contrast enhancement, sharpening, and denoising are available in the sidebar.
2. Review the annotated board and defect breakdown. YOLO locates six types of surface defects. With Groq configured, the app also sends image data to Groq for PCB validation and solder inspection, including checks for bridges, cold joints, and lifted pads.
3. Read the score and download the PDF inspection report. The app logs inspections to a local CSV and saves annotated images under `logs/`. Deployments configured with a Google service account and sheet URL can log inspection rows to Google Sheets.

The base score combines defect severity, density, and location. A detection’s severity contribution depends on its class, confidence, and share of the image area. Defects near the center receive an additional penalty. The dashboard recalculates the score when the solder scan adds findings. [Grading implementation](grading_engine.py)

| Score | Grade | Dashboard interpretation |
| --- | --- | --- |
| 90–100 | A | Ship |
| 75 to below 90 | B | Minor rework |
| 60 to below 75 | C | Mandatory rework |
| 45 to below 60 | D | Major rework |
| Below 45 | Reject | Scrap |

## Detection results

The project’s model card reports an 80/20 training and validation split on DeepPCB and custom board images. The validation set contained **428 images and 2,163 labeled defects**. The table reproduces the reported results for `best.pt` at epoch 45. [Original model card in the dashboard](app.py)

| Defect | Precision | Recall | mAP@50 |
| --- | ---: | ---: | ---: |
| Missing hole | 95.4% | 76.9% | 81.1% |
| Mouse bite | 89.8% | 73.0% | 77.1% |
| Open circuit | 92.2% | 60.9% | 65.3% |
| Short | 91.9% | 75.1% | 78.8% |
| Spur | 91.6% | 65.5% | 70.7% |
| Spurious copper | 89.7% | 62.9% | 66.9% |
| **Overall** | **91.8%** | **69.0%** | **73.3%** |

The model card also reports **48.5% mAP@50–95**, **78.9% F1**, and inference times of approximately **180–400 ms on CPU** and **28 ms on a T4 GPU**. These figures describe the detector. A separate saved batch run over **146 board images** produced **57 detections** and assigned **146 A grades**. Its manual grade column was empty, so board-grade accuracy is unknown.

## Run locally

From the cloned repository, create and activate a Python virtual environment, then run the following commands. The dashboard loads the included `best.pt` checkpoint.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To enable Groq vision, copy `.env.example` to `.env` and set `GROQ_API_KEYS`. Local YOLO inspection works independently. For Google Sheets logging, set `gcp_service_account` and `GSHEET_URL` in Streamlit secrets and give the service account write access to the sheet.

## Evaluate a folder

Place board images in a local `PCB/` directory or pass an image directory with `--input`. The batch evaluator runs YOLO and writes annotated images and a per-image CSV. The second command below reads the results after you enter reference grades in the `gt_grade` column.

```sh
python batch_eval.py --input PCB --output output
python batch_eval.py --output output --metrics
```

Use `--preprocess` to apply image enhancement or `--model DeepPCB.pt` to select the alternate checkpoint. A fresh inference run writes a new `results.csv` in the selected output directory. The metrics report includes all labeled rows in overall accuracy. Its per-grade table and confusion matrix cover A, B, C, and Reject.

## Repository guide

| File | Role |
| --- | --- |
| [app.py](app.py) | Streamlit dashboard, image capture, preprocessing, merged inspection results, and PDF export |
| [grading_engine.py](grading_engine.py) | YOLO inference, class thresholds, severity weights, and grade calculation |
| [groq_vision.py](groq_vision.py) | PCB validation and solder-defect detection |
| [batch_eval.py](batch_eval.py) | Folder-based inference and comparison with manually assigned grades |
| [cloud_logger.py](cloud_logger.py) | Local inspection history and Google Sheets integration |
| [dataset.yaml](dataset.yaml) | Original dataset configuration with training-environment paths |

**Project team** · Saamarth S, Pratheeksha M R, Aditya Adiga, Aniruddh N, and Stuthi Prabhakar · RV College of Engineering, Bangalore
