# EcoVision AI: Intelligent Nature & Waste Classification

This project provides a complete, clean, and modular pipeline for fine-tuning a pre-trained **MobileNetV2** model on a custom image classification dataset. It includes both a robust training script and a fully functional Flask web application to test the model.

The model is currently designed to classify images into exactly three categories, but it dynamically adapts to your dataset:
- 🌻 **Sunflower**
- 🌹 **Rose**
- 🗑️ **Garbage** (specifically waste-related items)

## Features

- **Transfer Learning with MobileNetV2:** Uses a highly efficient pre-trained MobileNetV2 base model (frozen) with a custom dense head for fast and accurate training.
- **Dynamic Class Mapping:** Automatically reads your dataset folders and generates a mapping (`class_indices.json`), avoiding hardcoded labels and allowing for seamless scale-up.
- **Data Augmentation:** Utilizes `ImageDataGenerator` for robust training with rescaling, rotations, horizontal flips, and zooms.
- **Clean Prediction Logic:** The web app explicitly outputs the predicted probability percentages for *all* classes without arbitrary thresholding logic.
- **Interactive Web UI:** A built-in Flask web server (`app.py`) lets you upload images and view prediction confidence directly in the browser.

## Project Structure
```text
.
├── main.py              # Training script (MobileNetV2 Transfer Learning)
├── app.py               # Flask Web Application for testing predictions
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation
├── dataset/             # Your image data (balanced and cleaned)
│   ├── train/           # Training images
│   └── val/             # Validation images
├── static/              # CSS and uploaded images for the web app
└── templates/           # HTML templates for the web app
```

## Setup Instructions

1. **Clone or Download the Project:**
   Navigate to the project directory in your terminal.

2. **Install Dependencies:**
   It is highly recommended to use a virtual environment. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare Your Dataset:**
   Organize your dataset into two separate folders: `train` and `val`. Inside each of these folders, create subfolders for each of your classes.
   
   Example:
   ```text
   dataset/
   ├── train/
   │   ├── garbage/
   │   ├── rose/
   │   └── sunflower/
   └── val/
       ├── garbage/
       ├── rose/
       └── sunflower/
   ```

## 1. Training the Model

To train the model from scratch, simply run the main training script. It will automatically delete old models, read the dataset, train for 25 epochs, and save the new weights.

```bash
python main.py
```

**What it does:**
- Outputs the dynamic class mapping to `class_indices.json`.
- Saves the trained model as `model_clean.keras`.

## 2. Running the Web Application

Once the model has been trained, you can start the interactive web application to classify new images.

```bash
python app.py
```

- Open your browser and navigate to **http://127.0.0.1:5000**.
- Upload a picture of a sunflower, rose, or piece of garbage.
- The UI will instantly display the confidence percentages for all three classes and highlight the highest probability prediction.

## Output Artifacts

After running the training script, the following files will be available for the app to use:
- **`model_clean.keras`**: The fully trained MobileNetV2 model.
- **`class_indices.json`**: A JSON dictionary mapping class names to their numerical indices.
