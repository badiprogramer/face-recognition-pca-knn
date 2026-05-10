This project was created mainly for educational purposes. Some paths and configurations were originally adapted to a local Windows environment and may require adjustments before running on another machine


# Face Recognition using PCA and KNN

Python project created for the Biometrics course at Jagiellonian University.

The system performs face recognition using:
- Principal Component Analysis (PCA)
- K-Nearest Neighbors (KNN)

The project includes:
- image preprocessing,
- PCA dimensionality reduction,
- KNN classification,
- evaluation pipeline,
- prediction on unseen images.

---

# Dataset

The original dataset contains face images of approximately 30 individuals.

Due to privacy reasons, the dataset is not included in the repository.

The project was trained and tested on a private collection of face images gathered with permission from friends and family members.

---

# Project Structure

data/
- RAW/ — raw images grouped by person
- PROCESSED_AND_SPLIT/
  - train/
  - test/
- OUTSIDE_THE_SYSTEM/ — images of people outside the dataset
- PREDICT/ — images used for prediction

models/
- saved PCA components, KNN model and labels

output/
- training reports
- eigenfaces
- average face visualizations

source/
- source code

---

# Libraries

- opencv-python
- numpy
- scikit-learn
- matplotlib
- tqdm

---

# Modules

## config.py
Contains all configuration parameters:
- paths,
- PCA settings,
- KNN settings,
- thresholds.

## process_and_split.py
Responsible for:
- preprocessing images,
- splitting data into train/test sets,
- saving processed datasets.

## pca.py
Implements:
- PCA transformation,
- eigenfaces,
- dimensionality reduction,
- reconstruction.

## model.py
Wrapper around the KNN classifier:
- saving/loading models,
- label handling.

## train.py
Responsible for:
- training,
- evaluation,
- generating reports,
- testing unknown individuals,
- saving results.

## predict.py
Predicts identities for images placed inside:
data/PREDICT/

The script displays:
- original image,
- processed image,
- reconstruction,
- prediction probabilities.

---

# Results

The project generates:
- accuracy metrics,
- confusion matrix,
- classification report,
- eigenfaces,
- average face visualization.

The model performs well on images captured in conditions similar to the training data, but generalization to significantly different images remains limited due to the classical PCA + KNN approach.

---

# Running the Project

1. Prepare the dataset inside the `RAW/` directory.
2. Configure the parameters in `config.py`.
3. Run the following commands:

```bash
python process_and_split.py
python train.py
```

4. Add images to the `data/PREDICT/` directory.
5. Run the prediction script:

```bash
python predict.py
```
