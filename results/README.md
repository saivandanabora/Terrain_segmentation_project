# Terrain Segmentation for Off-Road Ground Robots

**Authors:** Sai Vandana Boora and Rohak Krishna  
**Programme:** Master's in Robotics Engineering, University of Europe for Applied Sciences  
**Model:** U-Net | **Dataset:** RUGD sample | **Framework:** PyTorch

## 1. Project Overview

This project implements supervised semantic segmentation for off-road terrain using a U-Net convolutional neural network. Semantic segmentation assigns a class to each pixel in an RGB image. Unlike image classification, it identifies the spatial distribution of terrain and objects rather than one label for the entire image.

The goal is to investigate how visual terrain understanding could support perception for off-road mobile robots. The model distinguishes up to 25 RUGD classes, including dirt, grass, water, trees, gravel, rocks and human-made objects. This is a small CPU-based proof of concept, not a validated navigation or obstacle-avoidance system.

## 2. Dataset and Inputs

| Item | Description |
|---|---|
| Dataset | RUGD (Robot Unstructured Ground Driving) sample |
| Input images | 26 RGB PNG images |
| Target annotations | 26 corresponding RGB PNG segmentation masks |
| Sample original size | 688 × 550 pixels (width × height) |
| Model input size | 256 × 256 pixels |
| Classes | 25 (IDs 0–24, including void) |
| Training | 20 image-mask pairs (76.9%) |
| Validation | 6 image-mask pairs (23.1%) |
| Split seed | 42 |
| Annotation validation | 26 masks, 9,838,400 pixels checked, 0 unknown RGB colours |

**Dataset source:** [RUGD project website](http://rugd.vision/).  
**Kaggle dataset:** [RUGD Terrain Segmentaion](https://www.kaggle.com/datasets/saivandanaboora/rugd-terrain-segmentaion) (URL inferred from the notebook's recorded Kaggle dataset path; access and availability were not independently verified).

Expected dataset directory after attaching the sample dataset in Kaggle:

```text
RUGD_sample-data/
├── images/
│   ├── creek_00001.png
│   ├── creek_02001.png
│   └── ...
├── annotations/
│   ├── creek_00001.png
│   ├── creek_02001.png
│   └── ...
└── RUGD_annotation-colormap.txt
```

Image and annotation filenames must match. The full dataset is not included in this repository package.

### Sample Input and Ground Truth

![Actual notebook output showing an original RGB terrain image and its ground truth annotation](notebook_sample_input_and_annotation.png)

The left panel is the image supplied to the segmentation pipeline. The right panel is the dataset's colour-coded ground truth mask, not a prediction.

### Class IDs and RGB colours

The notebook reads this class-colour mapping from the RUGD annotation file. The original RGB annotation is converted to integer class IDs before training.

| ID | Class | RGB |
|---:|---|---|
| 0 | void | 0, 0, 0 |
| 1 | dirt | 108, 64, 20 |
| 2 | sand | 255, 229, 204 |
| 3 | grass | 0, 102, 0 |
| 4 | tree | 0, 255, 0 |
| 5 | pole | 0, 153, 153 |
| 6 | water | 0, 128, 255 |
| 7 | sky | 0, 0, 255 |
| 8 | vehicle | 255, 255, 0 |
| 9 | container/generic-object | 255, 0, 127 |
| 10 | asphalt | 64, 64, 64 |
| 11 | gravel | 255, 128, 0 |
| 12 | building | 255, 0, 0 |
| 13 | mulch | 153, 76, 0 |
| 14 | rock-bed | 102, 102, 0 |
| 15 | log | 102, 0, 0 |
| 16 | bicycle | 0, 255, 128 |
| 17 | person | 204, 153, 255 |
| 18 | fence | 102, 0, 204 |
| 19 | bush | 255, 153, 204 |
| 20 | sign | 0, 102, 102 |
| 21 | rock | 153, 204, 255 |
| 22 | bridge | 102, 255, 255 |
| 23 | concrete | 101, 101, 11 |
| 24 | picnic-table | 114, 85, 47 |

## 3. Methodology

The methodology is **supervised deep learning using a U-Net encoder–decoder for multiclass semantic segmentation**.

![Methodology flowchart showing dataset, preprocessing, split, training, inference and evaluation](diagram_methodology.png)

1. **Dataset discovery:** Locate the image, annotation and colour-map files.
2. **Annotation validation:** Check the annotation RGB colours against the RUGD colour map.
3. **Preprocessing:** Resize RGB images using bilinear interpolation, scale pixel values to 0–1 and convert to channel-first float tensors. Resize annotations with nearest-neighbour interpolation to preserve class colours, then convert RGB values to class IDs.
4. **Dataset split:** Randomly select 20 training pairs and 6 validation pairs with seed 42. Use a batch size of 4.
5. **Model training:** Train U-Net with multiclass cross-entropy and Adam for 10 epochs.
6. **Inference:** Apply argmax to the 25 per-pixel class logits to create a segmentation mask.
7. **Evaluation:** Compare predictions against the validation masks using pixel accuracy, mean intersection over union (mIoU), loss curves and a confusion matrix.

### Preprocessed Training Batch

![Actual notebook training batch showing four input images and four class-ID segmentation masks](notebook_training_batch.png)

The top row displays four RGB images. The bottom row displays their preprocessed annotation masks. The notebook uses Matplotlib's tab20 palette for these class-ID displays; these colours are for visualization and are not necessarily the original RUGD annotation RGB colours.

## 4. Model Architecture

U-Net uses an encoder to extract spatial features, a bottleneck, and a decoder to restore the original image resolution. Skip connections concatenate encoder and decoder feature maps to retain spatial information.

![U-Net architecture diagram with encoder, bottleneck, decoder and skip connections](diagram_unet_architecture.png)

Each DoubleConv block contains two 3 × 3 convolution layers (padding 1), each followed by batch normalization and ReLU. Downsampling uses 2 × 2 max pooling; upsampling uses 2 × 2 transposed convolutions. A final 1 × 1 convolution outputs 25 class logits per pixel.

### Verified tensor shapes (example batch)

| Tensor | Shape | Meaning |
|---|---|---|
| Images | [4, 3, 256, 256] | Batch of four RGB inputs |
| Ground truth | [4, 256, 256] | Integer class ID per pixel |
| Model logits | [4, 25, 256, 256] | Scores for 25 classes at every pixel |
| Predictions | [4, 256, 256] | Argmax class ID at each pixel |

### Training configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch 2.11.0+cpu (recorded run) |
| Runtime | CPU, GPU unavailable |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | CrossEntropyLoss |
| Epochs | 10 |
| Batch size | 4 |
| Training batches per epoch | 5 |
| Validation batches per epoch | 2 |
| Encoder channels | 32, 64, 128, 256 |
| Bottleneck channels | 512 |

## 5. Experimental Results

These are the actual saved results from the supplied notebook, not simulated or newly trained results.

| Metric | Recorded value |
|---|---:|
| Validation pixel accuracy | **55.68%** |
| Validation mean IoU | **0.1096 (10.96%)** |
| Initial training loss | 2.8788 |
| Final training loss | 1.6653 |
| Initial validation loss | 3.2251 |
| Final validation loss | 1.8785 |

### 5.1 Training and Validation Loss Curve

![Actual U-Net training and validation loss graph for ten epochs](notebook_loss_curve.png)

| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 1 | 2.8788 | 3.2251 |
| 2 | 2.5313 | 3.1425 |
| 3 | 2.3642 | 3.0504 |
| 4 | 2.1903 | 3.0635 |
| 5 | 2.1252 | 2.9852 |
| 6 | 2.0159 | 2.8039 |
| 7 | 1.9176 | 2.7518 |
| 8 | 1.8050 | 2.6041 |
| 9 | 1.7267 | 2.5716 |
| 10 | 1.6653 | 1.8785 |

Training loss decreases across the recorded run. Validation loss generally decreases, with a small increase at epoch 4. This indicates optimization progress but does not establish reliable segmentation quality.

[Training history CSV](notebook_training_history.csv)

### 5.2 Confusion Matrix

![Actual 25-class confusion matrix generated from validation predictions](notebook_confusion_matrix.png)

The rows represent actual class IDs and the columns represent predicted class IDs. Diagonal cells count correctly classified pixels; off-diagonal cells count misclassifications. The heatmap shows that predictions are not equally successful across the class set. Since raw class-wise values are not saved in the supplied notebook, no per-class metric values are asserted here.

### 5.3 Segmentation Predictions

![Actual four validation examples with original image, ground truth mask and predicted mask](notebook_segmentation_results.png)

Each row corresponds to one validation example:

- **Left:** RGB terrain input.
- **Middle:** Ground truth class-ID mask.
- **Right:** Predicted class-ID mask produced by the trained U-Net.

The figure contains four predictions from the first validation batch. All six validation images were used by the evaluation loop. The class mask has one predicted class ID per pixel, not a bounding-box output; semantic segmentation does not require detection boxes. The predictions show substantial errors and must not be interpreted as reliable terrain classifications for real-world robotic navigation.

Both ground truth and prediction are shown with the same tab20 normalization over IDs 0–24. Tab20 has only 20 base colours, so some classes may appear similar or share colours in the plot.

### 5.4 Evaluation Metrics

- **Pixel accuracy:** Correctly classified validation pixels divided by all evaluated pixels.
- **Intersection over Union (IoU):** Correctly predicted pixels of a class divided by the union of its ground truth and predicted pixels.
- **Mean IoU:** Average IoU across classes with non-zero union, calculated from the confusion matrix.

Although 55.68% of validation pixels were classified correctly, the low mIoU of 10.96% indicates weak overlap across the evaluated classes. High-frequency classes can dominate pixel accuracy. The small dataset and limited training constrain the interpretation of these results.

[Evaluation results CSV](notebook_evaluation_results.csv) · [Saved notebook output log](notebook_output_log.txt)

## 6. Repository Structure

Keep the README and all linked files in the same GitHub repository directory. The PNG files have uniquely named paths to avoid collisions with older exported graphs.

```text
Terrain_segmentation_project/
├── README.md
├── terrain-segmentation.ipynb
├── requirements.txt
├── diagram_methodology.png
├── diagram_unet_architecture.png
├── notebook_sample_input_and_annotation.png
├── notebook_training_batch.png
├── notebook_loss_curve.png
├── notebook_confusion_matrix.png
├── notebook_segmentation_results.png
├── notebook_training_history.csv
├── notebook_evaluation_results.csv
└── notebook_output_log.txt
```

The five result images are extracted directly from the saved notebook. The two diagrams document its workflow and architecture. CSVs and the text log reproduce recorded notebook results. The original notebook content is unchanged.

**Result provenance:** An earlier exported project CSV recorded 60.47% pixel accuracy and 13.76% mean IoU. The saved notebook records 55.68% and 10.96%, respectively. The figures and metrics linked in this README are from the saved notebook; earlier exports must not be treated as the same verified run.

## 7. Running the Project

### Kaggle (recommended)

1. Open Kaggle and create a notebook or import `terrain-segmentation.ipynb`.
2. Attach the RUGD sample dataset containing the images, annotations and colour map.
3. Select a CPU runtime (the recorded run used CPU; GPU is optional).
4. Run the cells from top to bottom. The notebook discovers dataset folders under `/kaggle/input`.
5. Open the figures and metrics in the cell outputs.
6. Download the exported files from `/kaggle/working`.

### Local Jupyter

Install the dependencies and Jupyter:

```bash
pip install -r requirements.txt
pip install jupyter
jupyter notebook
```

Open the notebook. Replace each hard-coded `/kaggle/input` reference with the local dataset parent directory, and replace `/kaggle/working` with a writable local output directory (create it first). Then run the notebook. The dependency list is not a locked environment; exact results may vary because only the data split is seeded.

### Files generated by the notebook

| Output file | Purpose |
|---|---|
| loss_curve.png | Training and validation loss |
| confusion_matrix.png | 25-class validation confusion matrix |
| segmentation_results.png | Four visual prediction comparisons |
| evaluation_results.csv | Overall recorded metrics |
| unet_terrain_model.pth | Trained model state dictionary (recorded size: 29.69 MB) |
| Terrain_Segmentation_Project.zip | Notebook-generated archive of PNG, CSV and PTH files |

The notebook reports that a model checkpoint and ZIP were generated in Kaggle. Their actual binary contents were not embedded in the submitted notebook and are not included in this documentation package. Run the notebook or download the original Kaggle outputs to obtain them.

## 8. Limitations and Future Work

- The project uses only 26 image-mask pairs; a much larger and more diverse dataset is needed.
- The six validation images are used for metric reporting; no independent test set is available.
- Random frame splitting may place visually related scenes in training and validation; split by scene or sequence in future experiments.
- Investigate class imbalance, use training augmentation and consider class-weighted or Dice-based losses.
- Evaluate on held-out scenes, report per-class IoU, and use a 25-colour palette with a legend.
- Assess inference speed, uncertainty, traversability mapping and robotic safety before any deployment.

## 9. Conclusion

The project demonstrates an end-to-end terrain semantic segmentation workflow on a small RUGD sample. U-Net was successfully initialized, trained and evaluated on CPU. The recorded loss reduction shows learning progress, but the validation mIoU of 10.96% highlights the need for further training and evaluation. The system is an academic proof of concept and is not ready for autonomous navigation.

## 10. References

- RUGD: [Robot Unstructured Ground Driving dataset](http://rugd.vision/)
- Ronneberger, O., Fischer, P., and Brox, T. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597).
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html).
