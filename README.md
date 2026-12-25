# Neural Networks from Scratch

A university project developed for the **Optimization Methods for Machine Learning** course at Sapienza University of Rome.

The project focuses on the implementation and optimization of different neural network architectures, exploring both classical training approaches and optimization-based learning methods.

The implementations are developed without high-level machine learning frameworks such as PyTorch, TensorFlow, or Scikit-learn's neural network modules.

## Project Overview

The project investigates different approaches to learning an unknown nonlinear function from a set of noisy observations.

The implemented methods are organized into four sections:

### Q1.1 – Multilayer Perceptron (MLP)
Implementation of a shallow Multilayer Perceptron with hyperbolic tangent activation functions.

The objective is to optimize the network parameters to approximate the target function.

### Q1.2 – Radial Basis Function Network (RBF)
Implementation of a Gaussian Radial Basis Function network.

The model uses radial basis functions to represent nonlinear relationships, with optimization involving both output weights and RBF centers.

### Q2 – Extreme Learning Machine (ELM)
Implementation of an Extreme Learning Machine approach.

The hidden-layer parameters are randomly initialized and kept fixed, while the output weights are optimized to fit the training data.

### Q3 – Two-Block Decomposition
Implementation of a two-block optimization strategy for training a generalized RBF network.

The optimization alternates between two subproblems:
- Optimization of the output weights, keeping the RBF centers fixed.
- Optimization of the RBF centers, keeping the output weights fixed.

This approach illustrates the use of block-coordinate optimization in neural network training.

## Repository Structure

```text
neural-networks-from-scratch/
│
├── data/
│   └── dataset.csv
│
├── Q1.1 - MLP/
│
├── Q1.2 - RBF/
│
├── Q2 - Extreme Learning/
│
├── Q3 - Two-Block Decomposition/
│
└── README.md
```

Each folder contains the corresponding implementation and supporting files.

## Dataset

The project uses a dataset consisting of 250 observations generated from an unknown two-dimensional function, with added noise.

The dataset is included in the repository and is used as input for the training procedures.

## Main Topics

- Multilayer Perceptrons
- Radial Basis Function Networks
- Extreme Learning Machines
- Nonlinear function approximation
- Gradient-based optimization
- Block-coordinate optimization
- Numerical optimization for machine learning

## Academic Context

**Course:** Optimization Methods for Machine Learning  
**University:** Sapienza University of Rome  
**Project:** MLP and Generalized RBF Network

This project was developed as part of a group assignment, combining theoretical concepts from mathematical optimization with practical algorithm implementation.