# Audio Source Separation & AI Classification Pipeline

An end-to-end deep learning architecture built entirely in PyTorch that isolates audio stems (vocals, drums, bass) from complex real-world mixes and classifies the underlying sound structures using a custom Convolutional Neural Network (CNN).

## 🧠 Architecture Overview
This project bridges advanced digital signal processing with deep learning, moving beyond standard ambient noise datasets to handle dense, multi-layered audio engineering workflows (such as isolating a drum break in a heavy metal track or a walking bassline in a jazz recording). 

The entire pipeline is contained within a single, modular interactive notebook.

### The 4-Stage Pipeline:
1. **Source Separation (`demucs`):** Utilizes Facebook Research's Demucs AI to mathematically deconstruct a raw audio mix into four isolated stems (Vocals, Drums, Bass, Other).
2. **Feature Extraction (`torchaudio`):** Converts the isolated waveforms into high-resolution MelSpectrograms, mapping the temporal audio data into a 2D visual representation.
3. **Classification (PyTorch CNN):** Passes the spectrograms through a custom 2D Convolutional Neural Network (trained on the UrbanSound dataset) to identify and classify the distinct sonic profiles of each isolated stem.
4. **Latent Space Projection:** Extracts the 128-dimensional tensors from the CNN's fully connected layer and projects them into an interactive 3D t-SNE space via TensorBoard to visualize how the model clusters acoustic features.

## 🛠️ Tech Stack
* **Deep Learning Engine:** PyTorch, Torchaudio
* **Source Separation:** Demucs (Facebook Research)
* **High-Performance Computing:** NVIDIA CUDA (via Google Colab T4 GPU)
* **MLOps & Visualization:** TensorBoard

## 🚀 How to Run the Pipeline

Because this project relies on GPU acceleration and advanced C++ audio libraries, it is packaged as a Google Colab notebook for immediate, reproducible execution without local dependency hell.

1. Open the `.ipynb` file in [Google Colab](https://colab.research.google.com/).
2. Ensure the hardware accelerator is set to **T4 GPU** (`Runtime > Change runtime type`).
3. Run the notebook sequentially to:
   * Download and preprocess the training data.
   * Train the core CNN and save the weights.
   * Upload a custom `.wav` or `.mp3` mix for Demucs separation.
   * Generate the interactive 3D TensorBoard projection.

## 📊 Latent Space Visualization

Link to the Visualization : https://drive.google.com/file/d/1BPs_7WDBRnkIl4nWy3sAdCH3mMrl5Sx2/view?usp=sharing 
The notebook includes an embedded TensorBoard projector. By hooking into the forward pass of the neural network, the pipeline exports the 128-dimensional embeddings, allowing you to visually explore how the AI mathematically groups different audio frequencies and textures in 3D space.
