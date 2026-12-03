# Edge-IIoTset Dataset

This folder is the designated location for the Edge-IIoTset dataset used in this project. 
To ensure reproducibility and manage large data dependencies safely, the dataset must be downloaded manually and placed here.

## Dataset Details
- **Official Source**: [Mendeley Data / Kaggle (mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot)]
- **Paper Reference**: Ferrag, M. A., Friha, O., Hamouda, D., Maglaras, L., & Janicke, H. (2022). Edge-IIoTset: A New Comprehensive Realistic Cyber Security Dataset of IoT and IIoT Applications for Centralized and Federated Learning. IEEE Access.
- **Where to download**: You can download it via [Kaggle](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot).

## Instructions

1. Download the dataset zip file from Kaggle or Mendeley Data.
2. Extract the CSV file(s) into this `data/raw/` directory.
3. Supported filename variants include:
   - `DNN-EdgeIIoT-dataset.csv` (PRIMARY TARGET FOR EXPERIMENTS)
   - `ML-EdgeIIoT-dataset.csv` (Only use if primary is unavailable or testing classical ML)
4. The project code will automatically discover any CSV files placed here and select `DNN-EdgeIIoT-dataset.csv` for the deep learning pipeline. 

## Dataset Metadata Registration

When placing the dataset here, the data loader pipeline will automatically record the dataset version, file size, SHA-256 hash, and row/column counts into the audit logs during the dataset audit phase.

# CICIoT2023 (second dataset)

A local copy lives in `ciciot2023/` (ignored by git; its own folder so the Edge-IIoTset CSV discovery never picks it up):

- `ciciot2023.parquet` (718 MB): the full dataset, 46,776,697 rows × 43 columns. Copied from the kagglehub cache (`~/.cache/kagglehub/datasets/dhoogla/ciciotdataset2023/versions/2/`), Kaggle dataset `dhoogla/ciciotdataset2023`, CC BY-NC-SA 4.0. Citation: Neto et al., "CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment", Sensors 23(13), 2023.
- `cleaning_report.json`: the Kaggle uploader's notes on how the official CSVs were converted.
- `ciciot2023_sample_10000_per_category.csv` (22 MB): 10,000 random rows per category (8 categories, seed 42), all 43 columns, small enough to open in Excel.

`src/ciciot.py` still reads the dataset from the kagglehub cache; this copy is for browsing and backup.
