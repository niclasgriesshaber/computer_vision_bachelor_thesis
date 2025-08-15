# Learning a Feature Point Descriptor with Triplets of Image Patches

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)

> **Bachelor's Thesis in Computer Vision** - Department of Computer Science, University of Tübingen (2022)  
> **Supervisor**: Prof. Andreas Schilling (Chair of Visual Computing)

## 🎯 What This Is

My bachelor's thesis implementation demonstrating **computer vision and deep learning skills**. This project shows how I

- Implemented deep learning architectures (ResNet)
- Worked with large-scale datasets (MegaDepth - 200 GB)
- Applied epipolar geometry for ground truth construction
- Built training pipelines with HPC integration (Tübingen's GPU Cluster)

The MegaDepth dataset contains 196 scenes. Every has multiple images with different illumination, view points, and angles. I first find corresponding 3D points between different images of the same scene using epipolar geometry constraints. I then use contrastive learning to train residual neural networks to construct invariant feature point descriptors.

## 🏗️ Project Structure

```
src/
├── notebooks/          # Research notebooks & experiments
└── slurm/              # HPC cluster scripts
```

## 🛠️ Tech Stack

**Deep Learning**: PyTorch, ResNet, Triplet Loss 
**Computer Vision**: OpenCV, SIFT, Epipolar Geometry  
**Infrastructure**: SLURM, TensorBoard, Jupyter  
**Data**: MegaDepth Dataset (large-scale dataset with depth information)