"""Empirical model and synchronous value iteration; no simulator internals."""
import numpy as np


class ModelBasedAgent:
    def __init__(self, states, actions, gamma=0.9, seed=None):
        self.states, self.actions = list(states), list(actions)
        self.si = {s: i for i, s in enumerate(states)}
        self.ai = {a: i for i, a in enumerate(actions)}
        self.gamma = gamma
        n, m = len(states), len(actions)
        self.P = np.full((n, m, n), 1/n)
        self.R = np.zeros((n, m))
        self.C = self.P.copy()  # continuation probabilities (exclude done)
        self.V = np.zeros(n)
        self.counts = np.zeros((n, m), dtype=int)

    def learn_model(self, episodes):
        n, m = len(self.states), len(self.actions)
        counts = np.zeros((n, m, n))
        continuing = np.zeros_like(counts)
        rewards = np.zeros((n, m))
        self.counts.fill(0)
        for episode in episodes:
            for s, a, r, ns, done in episode:
                i, j, k = self.si[s], self.ai[a], self.si[ns]
                self.counts[i, j] += 1
                counts[i, j, k] += 1
                continuing[i, j, k] += not done
                rewards[i, j] += r
        for i in range(n):
            for j in range(m):
                c = self.counts[i, j]
                self.P[i, j] = counts[i, j]/c if c else np.full(n, 1/n)
                self.C[i, j] = continuing[i, j]/c if c else self.P[i, j]
                self.R[i, j] = rewards[i, j]/c if c else 0
        self.V.fill(0)

    def run_value_iteration(self, theta=1e-4, max_iterations=1000):
        for iteration in range(max_iterations):
            new = (self.R + self.gamma * (self.C @ self.V)).max(axis=1)
            delta = np.max(np.abs(new-self.V))
            self.V = new
            if delta < theta:
                break
        self.iterations = iteration + 1

    def get_transition(self, state, action):
        return dict(zip(self.states, map(float, self.P[self.si[state], self.ai[action]])))

    def get_reward(self, state, action):
        return float(self.R[self.si[state], self.ai[action]])

    def get_value(self, state):
        return float(self.V[self.si[state]])

    def get_policy(self, state):
        i = self.si[state]
        return self.actions[int(np.argmax(self.R[i] + self.gamma * (self.C[i] @ self.V)))]
