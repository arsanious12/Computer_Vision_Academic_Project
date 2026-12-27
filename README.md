# Computer Vision Academic Project

An end-to-end academic Computer Vision project developed in Google Colab (GPU runtime), combining image classification, semantic segmentation, object detection, breed recognition, and few-shot learning.

## Project Overview & Notebooks

| Notebook | Description | Key Highlights / Metrics |
| :--- | :--- | :--- |
| `Classification.ipynb` | Main image classification pipeline trained with class weighting (`ResNet50` weights). | Best val loss: **0.0075** (epoch 2) |
| `Segmentation.ipynb` | Foreground segmentation using a U-Net architecture (`Tiny_UNet.keras`). | Test Loss: **0.2715** · Test Accuracy: **90.47%** |
| `YOLODetection.ipynb` | Bird detection using fine-tuned **YOLOv8n** (`yolov8n.pt`, 30 epochs, `imgsz=640`, batch 16). Bounding boxes are verified against ground-truth masks. | Precision: **98.82%** · Recall: **99.14%** · mAP@50: **98.94%** · mAP@50-95: **90.07%** |
| `cat_dog.ipynb` | Cat and dog breed classification trained on both **original** and **segmented** images. | **9** cat breeds · **21** dog breeds |
| `Bird.ipynb` | Few-shot bird species recognition using a small CNN trained from scratch with **batch-all triplet loss + auxiliary classifier** on 128x128 inputs (detected crops & segmented birds) with prototype embeddings. | Saved crop & segmented models + class prototypes |
| `individual_test.ipynb` | Anchor-vs-N-images evaluation and inference notebook loading all trained models and similarity threshold (`threshold.json`: **0.6915**). | Unified inference & evaluation |
| `test.ipynb` | Testing notebook for the classification pipeline. | Classification testing |

### Supported Breeds (Cat & Dog)
- **Cats (9 classes):** Birman, Bombay, British Shorthair, Egyptian Mau, Maine Coon, Persian, Ragdoll, Russian Blue, Sphynx
- **Dogs (21 classes):** American Bulldog, American Pit Bull Terrier, Basset Hound, Beagle, Chihuahua, English Cocker Spaniel, Great Pyrenees, Havanese, Japanese Chin, Keeshond, Leonberger, Miniature Pinscher, Newfoundland, Pomeranian, Pug, Saint Bernard, Samoyed, Scottish Terrier, Shiba Inu, Staffordshire Bull Terrier, Yorkshire Terrier
- **Birds (195 classes):** Full list available in `models/bird_classes.json` (inside the v1.0 release).

### Sample Prediction (`results.txt`)
```text
dog
japanese_chin 0.9993172883987427
```

## Pretrained Models & Dataset
- **Pretrained Models (`models.zip`):** Download from the [GitHub Release (v1.0)](https://github.com/arsanious12/Computer_Vision_Academic_Project/releases/tag/v1.0) and extract the `models/` folder (excluded from Git history due to GitHub's 100 MB per-file limit).
- **Dataset:** Not stored in this repository. The training notebooks include dataset download references (`gdown`) and expect paths to be configured at the top of each notebook.

## Tech Stack
- **Environment:** Google Colab (Tesla T4 GPU)
- **Frameworks:** TensorFlow / Keras, PyTorch, Ultralytics YOLOv8
- **Libraries:** NumPy, Pillow (PIL), Matplotlib, scikit-learn, `gdown`

## How to Run
1. Open the desired `.ipynb` notebook in **Google Colab** and select a **GPU runtime** (`Runtime` -> `Change runtime type` -> `T4 GPU`).
2. Download and extract `models.zip` from the [v1.0 Release](https://github.com/arsanious12/Computer_Vision_Academic_Project/releases/tag/v1.0) into your project directory (and include any required helper files such as `common.py` for `YOLODetection.ipynb`).
3. Update the dataset/model path variables at the top of the notebook to match your environment.
4. Run the cells sequentially.
