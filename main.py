from functools import cached_property

import numpy as np
from dataclasses import dataclass
from scipy.stats import norm
import matplotlib.pyplot as plt


@dataclass
class ReplicationCaseStudy:
    T: float = 1
    dt: float = 0.01
    r: float = 0.05
    sigma: float = 0.20
    M: int = 1
    S_0: float = 100
    K: float = 50
    mu: float = 0.30

    def __post_init__(self):
        np.random.seed(0)

    def Phi(self, x):
        return norm.cdf(x)

    @cached_property
    def N(self) -> int:
        return int(np.floor(self.T / self.dt))

    @cached_property
    def SS(self):
        SS = np.zeros((self.M, self.N))
        SS[:, 0] = self.S_0
        for i in range(1, self.N):
            Z = np.random.normal(0, 1, self.M)
            SS[:, i] = SS[:, i - 1] * np.exp((self.mu - 0.5 * self.sigma**2) * self.dt + self.sigma * np.sqrt(self.dt) * Z)
        return SS

    @property
    def V_replication(self):
        r = self.r
        K = self.K
        S_0 = self.S_0
        sigma = self.sigma
        T = self.T
        dt = self.dt

        d1 = ((r + 0.5 * sigma ** 2) * T - np.log(K / S_0)) / (sigma * np.sqrt(T))
        d2 = ((r - 0.5 * sigma ** 2) * T - np.log(K / S_0)) / (sigma * np.sqrt(T))
        V_0 = S_0 * self.Phi(d1) - K * np.exp(-r * T) * self.Phi(d2)
        V = np.zeros((self.M, self.N))
        V[:, 0] = V_0
        for i in range(1, self.N):
            t = dt * i

            dS = self.SS[:, i] - self.SS[:, i - 1]
            d1 = ((r + 0.5 * sigma ** 2) * (T - t) - np.log(K / self.SS[:, i - 1])) / (sigma * np.sqrt(T - t))
            Delta = self.Phi(d1)
            dV = r * (V[:, i - 1] - Delta * self.SS[:, i - 1]) * dt + Delta * dS
            V[:, i] = V[:, i - 1] + dV
        return V

    @property
    def V_exact(self):
        r = self.r
        K = self.K
        S_0 = self.S_0
        sigma = self.sigma
        T = self.T
        dt = self.dt

        V_exact = np.zeros((self.M, self.N))
        Delta_exact = np.zeros((self.M, self.N))
        for i in range(0, self.N):
            t = dt * i

            d1 = ((r + 0.5 * sigma ** 2) * (T - t) - np.log(K / self.SS[:, i])) / (sigma * np.sqrt(T - t))
            d2 = ((r - 0.5 * sigma ** 2) * (T - t) - np.log(K / self.SS[:, i])) / (sigma * np.sqrt(T - t))
            V_exact[:, i] = self.SS[:, i] * self.Phi(d1) - K * np.exp(-r * (T - t)) * self.Phi(d2)

            Delta_exact[:, i] = self.Phi(d1)
        return V_exact

    def run(self):
        V_replication = self.V_replication
        V_exact = self.V_exact

        plt.plot(np.arange(0, self.T, self.dt), V_exact.T, "k")
        plt.plot(np.arange(0, self.T, self.dt), V_replication.T, "r--")



if __name__ == '__main__':
    ReplicationCaseStudy().run()

    plt.legend(["Option Value", "Replication Strategy"])
    plt.ylabel("Option Value")
    plt.xlabel("time")
    plt.show()

