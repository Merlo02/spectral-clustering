# Spectral Clustering and Eigenvalue Computation Methods

## Overview

This project provides a practical implementation of the Spectral Clustering algorithm, a powerful technique for identifying non-convex clusters in data. It explores the entire pipeline, from the construction of a similarity graph to the use of its Laplacian matrix's eigenvectors for clustering.

Additionally, the project delves into a core component of the algorithm: the computation of eigenvalues. It explores and compares the efficiency of various numerical methods, including custom implementations, which are fundamental to the spectral clustering process. The implementation is done in Python using libraries such as NumPy, SciPy, and Matplotlib.

## Key Concepts Explored

*   **Similarity Graph Construction**: Building a k-Nearest Neighbors similarity graph to represent the relationships between data points.
*   **Laplacian Matrix**: Constructing the Degree and Laplacian matrices, whose properties reveal the underlying cluster structure of the data.
*   **Eigenvalue Decomposition**: Applying eigenvalue decomposition to the Laplacian matrix to determine the optimal number of clusters and to project the data into a lower-dimensional space.
*   **K-Means Clustering**: Using the k-means algorithm on the resulting eigenvectors to assign the final cluster labels.
*   **Eigenvalue Computation Analysis**: A comparative study of different methods for eigenvalue calculation, including custom implementations of the **Inverse Power Method** and **Deflation Method**, benchmarked against standard library functions for performance.

## Project Structure

This repository is organized as follows:

*   **`report.pdf`**: An in-depth technical report that illustrates the theoretical foundations, the implementation details, and a discussion of the results.

*   **`main.ipynb`**: Contains the end-to-end implementation of the Spectral Clustering algorithm. It covers all the steps from data loading and preprocessing to the final clustering and visualization.

*   **`compare.py`**: A script dedicated to the performance analysis of different eigenvalue calculation techniques. It provides a practical comparison between the custom-built numerical methods and the highly optimized functions available in `SciPy`.

## Recommended Workflow

To get a comprehensive understanding of the project, it is recommended to review the files in the following order:

1.  **Start with `report.pdf`** to grasp the theoretical background and the overall results of the analysis.
2.  **Install** the required frameworks from `requirements.txt`.
3.  **Explore `main.ipynb`** to see the practical, step-by-step application of the Spectral Clustering algorithm on the datasets. This script saves the matrix 'L' of the selected dataset to the file `matrix.npy`, which is then used to run the script `compare.py`
4.  **Finally, run `compare.py`** to delve deeper into the numerical analysis and observe the efficiency trade-offs of the different eigenvalue computation methods.
