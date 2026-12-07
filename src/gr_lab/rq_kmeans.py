import numpy as np
from sklearn.cluster import KMeans


def assign_nearest(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """
    X:       [N, D]，N 个输入向量
    centers: [K, D]，K 个已知中心
    返回:    [N]，每个输入选中的中心编号
    """
    dist = np.linalg.norm(X[:, None, :] - centers, axis=-1)
    labels = np.argmin(dist, axis=1)
    return labels


if __name__ == "__main__":
    X = np.array(
        [
            [0, 0], [0, 2], [2, 0], [2, 2],
            [8, 8], [8, 10], [10, 8], [10, 10],
        ],
        dtype=np.float32,
    )

    model = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10,
        max_iter=100,
    ).fit(X)

    centers = model.cluster_centers_  # [K, D]，学到的码本
    labels = assign_nearest(X, centers)  # [N]，你自己完成编码

    # TODO：根据 labels，从 centers 中取出每个样本的重构向量 X_hat
    X_hat = centers[labels]
    # TODO：计算 residual
    residual = X_hat - X
    # TODO：计算并打印重构 MSE
    mse_loss = np.pow(residual, 2).mean()
    print(mse_loss)