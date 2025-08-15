# Bachelor Thesis: Computer Vision Feature Matching with Deep Learning

## Project Overview

This repository contains the implementation and experiments for my Bachelor's thesis in Cognitive Science, focusing on **Computer Vision and Deep Learning for Feature Matching** using the MegaDepth dataset.

### Research Focus
- **Feature Descriptor Learning**: Training deep neural networks to learn robust feature descriptors for image matching
- **Triplet Loss Training**: Using triplet loss to learn discriminative feature representations
- **Epipolar Geometry**: Implementing epipolar constraints for accurate image pair matching
- **Multi-Scale Representation**: Exploring multi-scale feature extraction for improved matching accuracy

## Technology Stack

- **Deep Learning**: PyTorch, ResNet architectures
- **Computer Vision**: OpenCV, SIFT, epipolar geometry
- **Data Processing**: NumPy, PIL, Jupyter Notebooks
- **High-Performance Computing**: SLURM cluster scripts
- **Visualization**: TensorBoard, Matplotlib
- **Dataset**: MegaDepth (large-scale depth dataset)

## Repository Structure

```
TCML_Ordnerstruktur/
├── code/
│   └── MegaDepth/
│       ├── jupyter_notebooks/          # Development and experimentation
│       │   ├── resnet_model/           # ResNet-based feature learning
│       │   ├── epipolar_matching_final/ # Epipolar geometry implementation
│       │   ├── SIFT_Holger/            # SIFT feature extraction
│       │   ├── openCV/                 # OpenCV-based implementations
│       │   ├── experiments/            # Various experimental setups
│       │   ├── figures/                # Generated visualizations
│       │   └── training_pipeline/      # Training pipeline development
│       └── slurm_scripts/              # HPC cluster execution scripts
│           ├── resnet_model_1.0_final/ # Final ResNet model training
│           ├── resnet_model_quad_loss/ # Quadruplet loss experiments
│           ├── full_pipeline_50_fixed/ # Complete pipeline implementation
│           └── cnn_model_1.0/          # CNN-based approaches
├── data/
│   └── MegaDepth/
│       └── data.pdf                    # Dataset documentation
└── runs/                               # Training outputs (excluded from git)
    └── MegaDepth/
        ├── checkpoints/                # Model checkpoints
        ├── tensorboard/                # Training logs
        └── tracking_live/              # Training progress tracking
```

## Key Components

### 1. Feature Learning Models
- **ResNet-based Models**: Multiple ResNet architectures for feature descriptor learning
- **Triplet Loss**: Implementation of triplet loss for discriminative feature learning
- **Quadruplet Loss**: Extended loss functions for improved feature discrimination

### 2. Epipolar Geometry
- **Epipolar Matching**: Implementation of epipolar constraints for accurate image pair matching
- **Multi-Scale Representation**: Multi-scale feature extraction modules
- **Feature Point Identification**: Algorithms for identifying corresponding points between images

### 3. Traditional Computer Vision
- **SIFT Implementation**: Scale-Invariant Feature Transform implementation
- **OpenCV Integration**: Traditional computer vision techniques
- **Feature Matching**: Various feature matching algorithms

### 4. Training Pipeline
- **SLURM Scripts**: High-performance computing cluster execution
- **TensorBoard Logging**: Training progress visualization
- **Checkpoint Management**: Model state saving and loading

## Getting Started

### Prerequisites
- Python 3.7+
- PyTorch
- OpenCV
- NumPy
- PIL
- Jupyter Notebooks
- TensorBoard

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd TCML_Ordnerstruktur

# Install dependencies (create requirements.txt if needed)
pip install torch torchvision opencv-python numpy pillow jupyter tensorboard
```

### Running Experiments

#### Jupyter Notebooks
```bash
cd code/MegaDepth/jupyter_notebooks
jupyter notebook
```

#### SLURM Cluster Execution
```bash
cd code/MegaDepth/slurm_scripts/resnet_model_1.0_final
sbatch resnet_model_1.0_final.sbatch
```

## Research Contributions

1. **Deep Feature Learning**: Novel approaches to learning discriminative feature descriptors using deep neural networks
2. **Multi-Scale Feature Extraction**: Implementation of multi-scale representation for improved feature matching
3. **Epipolar Constraint Integration**: Combining deep learning with geometric constraints for robust matching
4. **Triplet Loss Optimization**: Investigation of different loss functions for feature learning

## Results and Findings

The project demonstrates:
- Improved feature matching accuracy through deep learning approaches
- Effectiveness of triplet loss for learning discriminative features
- Benefits of combining geometric constraints with learned features
- Scalability of the approach on large-scale datasets

## Files Excluded from Git

The following large files are excluded via `.gitignore`:
- **Model checkpoints** (`.pth.tar` files) - 45MB each
- **TensorBoard logs** (`.tfevents` files) - 40-70MB each  
- **SLURM job outputs** (`.out` files) - 45-47MB each
- **Jupyter notebook checkpoints** - 25-33MB each
- **Training tracking files** - 14MB each

## Author

**Niclas Griesshaber**  
Bachelor's Thesis in Cognitive Science  
Visual Computing Track  
University of Tübingen

## License

This project is part of academic research. Please cite appropriately if using any code or methodologies from this work.

## Acknowledgments

- MegaDepth dataset creators
- PyTorch and OpenCV communities
- University of Tübingen HPC cluster support
