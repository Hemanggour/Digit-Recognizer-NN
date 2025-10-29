# Digit Recognizer Neural Network

## Overview
This project implements a digit recognition system using a neural network. The system is trained on the MNIST dataset and provides a graphical user interface (GUI) for users to draw digits and get predictions in real-time.

## Project Structure
- **`main.py`**: Contains the GUI implementation using Tkinter and the logic for digit prediction using the trained model.
- **`train.ipynb`**: Jupyter Notebook used for training the neural network on the MNIST dataset.
- **`digit_recognizer.keras`**: The trained neural network model saved in Keras format.
- **`debug/`**: Directory for storing debug images generated during prediction.

## Features
- **Training**: The model is trained on the MNIST dataset using convolutional layers for feature extraction.
- **Prediction**: A Tkinter-based GUI allows users to draw digits, which are then processed and predicted by the trained model.
- **Debugging**: Debug images are saved during predictions to visualize the preprocessing steps.

## Requirements
- Python 3.10+
- TensorFlow
- NumPy
- Pillow
- Tkinter

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Hemanggour/Digit-Recognizer-NN.git
   cd Digit-Recognizer-NN
   ```
2. Install the required dependencies:
   ```bash
   pip install tensorflow numpy pillow
   ```

## Usage
### Training the Model
1. Open the `train.ipynb` notebook in Jupyter.
2. Run all cells to train the model on the MNIST dataset.
3. The trained model will be saved as `digit_recognizer.keras`.

### Running the GUI
1. Execute the `main.py` script:
   ```bash
   python main.py
   ```
2. Use the canvas to draw a digit.
3. Click the "Predict" button to see the model's prediction.

### Debugging
- Debug images are saved in the `debug/` directory to inspect the preprocessing steps and input to the model.

## `train.ipynb`

### What it Does
The `train.ipynb` notebook is used to train the neural network model on the MNIST dataset. It includes the following steps:
- Loading and preprocessing the MNIST dataset.
- Defining the architecture of the neural network using TensorFlow and Keras.
- Training the model with the training dataset.
- Evaluating the model's performance on the test dataset.
- Saving the trained model as `digit_recognizer.keras` for later use.

### How to Use
1. Open the `train.ipynb` file in Jupyter Notebook or any compatible environment.
2. Execute the cells sequentially to:
   - Load the MNIST dataset.
   - Train the neural network.
   - Evaluate the model's accuracy.
   - Save the trained model.
3. Ensure that the required dependencies are installed before running the notebook.

## Acknowledgments
- The MNIST dataset is used for training the model.
- TensorFlow and Keras are used for building and training the neural network.
