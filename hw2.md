# HW2

## PCA reductions

reduce the data to 2 components aka axes that best capture the variance in the data

## Kmeans clustering

group the data into k distinct clusters
where each data point belongs to the cluster with the nearest mean
the x axis is more important than the y axis meaning that the variance in it is higher than in y

## the Elobow method

determine the optimal number of k clusters

a lower inertia  mean the values are more compact and the data points are closer to the cluster centers

## GMM

- Number of Components: the most critical parameter, as it determines the number of clusters in the model

- Weights: also called mixing coefficients, represent the prior probability of a data point belonging to a specific cluster. They are a set of values, one for each component, that must sum to 1. A higher weight for a component means it's more likely to generate data points.

- Means: The mean of each Gaussian component is the center of the cluster. It is a vector that defines the location of the cluster in the feature space. The mean for a cluster is essentially the average of all data points belonging to that cluster.

- Covariance: The covariance matrix of each Gaussian component describes the shape, size, and orientation of the cluster. This is a key difference from K-Means, which assumes spherical clusters.

  - full: Each component has its own full, unconstrained covariance matrix. This allows clusters to take on any elliptical shape and orientation.

  - tied: All components share a single, full covariance matrix. This assumes all clusters have the same shape and orientation, but their locations can differ.

  - diag: Each component has its own diagonal covariance matrix. This means the covariance matrix only has non-zero values on its diagonal, which assumes the features are independent within each cluster. This results in axis-aligned elliptical clusters.

  - spherical: Each component has its own scalar variance. This assumes the features are not correlated and have equal variance, resulting in spherical clusters. This is analogous to K-Means.

- Regularization This small, non-negative value is added to the diagonal of the covariance matrices to ensure they are positive definite. Without this, the matrices could become singular during the optimization process, leading to computational errors. It acts as a safety measure to stabilize the algorithm.

- Convergence Threshold The GMM algorithm uses an iterative approach (Expectation-Maximization) to find the best parameters. The tol parameter defines the convergence criterion. The algorithm stops when the change in the model's log-likelihood between consecutive iterations is less than this threshold.

- Initialization The initial guess for the model's parameters can significantly affect the final outcome. GMM is a non-convex optimization problem, so it's susceptible to getting stuck in local optima.

  - kmeans: This is a common and effective method where the initial means and covariances are derived from the results of a simple K-Means clustering run on the data.

  - random: The parameters are initialized with random values. This can be less stable than K-Means initialization but can be a good starting point for multiple runs to avoid local optima.

## E-step

Its purpose is to calculate the responsibilities of each Gaussian component for each data point. A responsibility is the probability that a given data point belongs to a particular cluster.

## M-step

It uses the responsibilities calculated in the E-step to update the GMM's parameters—the weights, means, and covariances—to maximize the log-likelihood of the data. This step refines the model by adjusting the parameters to better fit the data based on the cluster assignments from the E-step.

## fit

The fit method iteratively refines the GMM's parameters (weights, means, and covariances) until the model converges.

After each E-step and M-step cycle, it computes the new log-likelihood and compares the change from the previous iteration. If the change is smaller than the self.tol (tolerance) threshold, the algorithm has converged, and the loop breaks.
