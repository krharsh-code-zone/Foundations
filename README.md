# ML & AI Algorithms from Scratch

## Overview
This repository is a growing collection of core machine learning and artificial intelligence algorithms built entirely from the ground up. 

The primary goal of this project is to translate raw mathematical formulas and algorithmic mechanics into working code without relying on high-level abstractions or black-box APIs (like `scikit-learn`). Implementations heavily utilize `numpy` for vectorized mathematical operations, custom distance metrics, and efficient matrix manipulations.

## Repository Structure
This repository is organized by algorithmic family. Each directory contains its own detailed `README.md` with specific documentation, mathematical context, and execution instructions for the models within.

```text
ml-algorithms-from-scratch/
├── README.md
├── clustering/
│   ├── README.md
│   ├── k_mean++.ipynb
│   └── dbscan_learning.ipynb
|
├── Feed-Forward neural network/
|  ├── main.py
|  ├── demo_data/
|  │   ├── california_housing_train.csv
|  │   └── california_housing_test.csv
|  ├── images/
|  |   ├── Single Output Training
|  |   └── Multi-Output Training
|  └── README.md
|
└── future_implementations/    
```

## Discription
- [Clustering](./clustering) : This contains algorithms like [K_mean++](./clustering/k_mean++.ipynb) and [DBScan](./clustering/dbscan_learning.ipynb) to find similarities in un-labeled data.
- [Feed-Forward neural network](./feed_forward_neural_network) : This is highly customizable general purpose feed forward neural network.
