import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal

class GaussianMixtureModel:
    def __init__(self, K, max_iter=100, tol=1e-4):
        self.K = K
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X):
        N, D = X.shape

        # 초기화
        self.pi = np.full(self.K, 1.0 / self.K)
        self.mu = X[np.random.choice(N, self.K, replace=False)]
        self.sigma = np.array([np.eye(D) for _ in range(self.K)])

        log_likelihood_old = -np.inf

        for i in range(self.max_iter):
            # E-step
            responsibilities = np.zeros((N, self.K))
            for k in range(self.K):
                rv = multivariate_normal(mean=self.mu[k], cov=self.sigma[k])
                responsibilities[:, k] = self.pi[k] * rv.pdf(X)

            # Normalize responsibilities
            sum_resp = responsibilities.sum(axis=1, keepdims=True)
            responsibilities /= sum_resp

            # 로그 가능도 계산
            log_likelihood = np.sum(np.log(sum_resp))

            # 수렴 조건 확인
            if np.abs(log_likelihood - log_likelihood_old) < self.tol:
                print(f"{i}번째 반복에서 조기 수렴")
                break
            log_likelihood_old = log_likelihood

            # M-step
            N_k = responsibilities.sum(axis=0)
            for k in range(self.K):
                self.mu[k] = np.sum(responsibilities[:, k:k+1] * X, axis=0) / N_k[k]
                diff = X - self.mu[k]
                self.sigma[k] = np.dot((responsibilities[:, k:k+1] * diff).T, diff) / N_k[k] + np.eye(D) * 1e-6
                self.pi[k] = N_k[k] / N

        self.responsibilities = responsibilities
        return self


# -------------------------------
# 예시 데이터 생성 및 모델 학습
# -------------------------------
np.random.seed(42)
X1 = np.random.multivariate_normal([0, 0], np.eye(2), 99)
X2 = np.random.multivariate_normal([5, 5], np.eye(2), 99)
X3 = np.random.multivariate_normal([0, 5], np.eye(2), 99)
X = np.vstack([X1, X2, X3])

gmm = GaussianMixtureModel(K=3, max_iter=50)
gmm.fit(X)

# -------------------------------
# 시각화
# -------------------------------
fig, ax = plt.subplots(figsize=(8, 6))

# 하드 클러스터링 할당
cluster_labels = np.argmax(gmm.responsibilities, axis=1)

colors_map = {0: 'red', 1: 'blue', 2: 'green'}
data_colors = [colors_map[label] for label in cluster_labels]

ax.scatter(X[:, 0], X[:, 1], c=data_colors, s=30, alpha=0.6, edgecolors='none')

X_grid, Y_grid = np.meshgrid(np.linspace(-4, 9, 100), np.linspace(-4, 8, 100))
pos = np.dstack((X_grid, Y_grid))

for k in range(gmm.K):
    rv = multivariate_normal(mean=gmm.mu[k], cov=gmm.sigma[k])
    ax.contour(X_grid, Y_grid, rv.pdf(pos), levels=[0.02, 0.08], colors='black', linewidths=1.5)
    ax.scatter(gmm.mu[k, 0], gmm.mu[k, 1], c=colors_map[k], marker='o', s=250,
               edgecolor='black', zorder=10, label=f'Component {k+1} Mean')

ax.set_xlabel("Feature $x_1$")
ax.set_ylabel("Feature $x_2$")
ax.grid(True, linestyle='--', alpha=0.5)
plt.show()
