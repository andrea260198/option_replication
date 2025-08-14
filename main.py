from functools import cached_property

import numpy as np
from dataclasses import dataclass
from scipy.stats import norm
import matplotlib.pyplot as plt



@dataclass
class Program:
    T: float = 1
    dt: float = 0.0001
    r: float = 0.10
    sigma: float = 0.20
    M: int = 1
    S_0: float = 100
    K: float = 100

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
            SS[:, i] = SS[:, i - 1] * np.exp((self.r - 0.5 * self.sigma**2) * self.dt + self.sigma * np.sqrt(self.dt) * Z)
        return SS

    def run(self):
        r = self.r
        K = self.K
        S_0 = self.S_0
        sigma = self.sigma
        T = self.T
        dt = self.dt

        d1 = ((r + 0.5 * sigma**2) * T - np.log(K / S_0)) / (sigma * np.sqrt(T))
        d2 = ((r - 0.5 * sigma ** 2) * T - np.log(K / S_0)) / (sigma * np.sqrt(T))

        V_0 = S_0 * self.Phi(d1) - K * np.exp(-r * T) * self.Phi(d2)

        V = np.zeros((self.M, self.N))
        V[:, 0] = V_0

        Delta_replication = np.zeros((self.M, self.N))

        for i in range(1, self.N):
            t = dt * i

            dS = self.SS[:, i] - self.SS[:, i - 1]
            d1 = ((r + 0.5 * sigma**2) * (T-t) - np.log(K / self.SS[:, i-1])) / (sigma * np.sqrt(T-t))
            Delta = self.Phi(d1)
            dV = r * (V[:, i - 1] - Delta * self.SS[:, i-1]) * dt + Delta * dS
            V[:, i] = V[:, i - 1] + dV

            Delta_replication[:, i-1] = Delta



        V_exact = np.zeros((self.M, self.N))
        Delta_exact = np.zeros((self.M, self.N))

        for i in range(0, self.N):
            t = dt * i

            d1 = ((r + 0.5 * sigma ** 2) * (T - t) - np.log(K / self.SS[:, i])) / (sigma * np.sqrt(T - t))
            d2 = ((r - 0.5 * sigma ** 2) * (T - t) - np.log(K / self.SS[:, i])) / (sigma * np.sqrt(T - t))
            V_exact[:, i] = self.SS[:, i] * self.Phi(d1) - K * np.exp(-r * (T - t)) * self.Phi(d2)

            Delta_exact[:, i] = self.Phi(d1)

        diff = V - V_exact

        #plt.plot(diff.T)

        plt.plot(V_exact.T, "k")
        plt.plot(V.T, "r--")
        plt.legend(["Exact", "Replication"])

        #Delta_diff = np.abs(Delta_replication - Delta_exact)
        #plt.plot(Delta_diff[:, :-1].T, "k")

        plt.show()






if __name__ == '__main__':
    Program().run()

