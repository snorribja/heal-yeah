## Principal Component Analysis (PCA)

Principal component analysis (PCA) is a linear dimensionality reduction technique that summarizes high-dimensional data using a smaller set of orthogonal directions called principal components. The first component captures the greatest variance across cells. Each subsequent component captures the greatest remaining variance subject to being orthogonal to the preceding components.

Let X be the cell-by-gene matrix of log-normalized expression after centering each gene across cells. For n cells, we compute the gene-by-gene covariance matrix S and its eigenvectors vⱼ:

S = XᵀX / n

Svⱼ = λⱼvⱼ

Each eigenvalue λⱼ gives the variance along its corresponding component. To obtain a k-dimensional representation, we collect the eigenvectors with the k largest eigenvalues in Vₖ and project the centered data onto them:

Z = XVₖ

In our analysis, we used the first 50 principal components to quantify injury-associated shifts in cell state after matching genes across mouse and zebrafish.
