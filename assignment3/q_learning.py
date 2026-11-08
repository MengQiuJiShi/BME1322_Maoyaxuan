"""Sequential off-policy tabular Q-learning."""
import random
import numpy as np


class QLearningAgent:
    def __init__(self, states, actions, gamma=0.9, alpha=0.5,
                 epsilon=0.3, epsilon_decay=0.995, epsilon_min=0.05, seed=None):
        self.states, self.actions = list(states), list(actions)
        self.si = {s: i for i, s in enumerate(states)}
        self.ai = {a: i for i, a in enumerate(actions)}
        self.gamma, self.alpha = gamma, alpha
        self.epsilon, self.epsilon_decay, self.epsilon_min = epsilon, epsilon_decay, epsilon_min
        self.rng = random.Random(seed)
        self.Q = np.zeros((len(states), len(actions)))

    def learn(self, episodes, mode="fixed"):
        for episode in episodes:
            for transition in episode:
                self.update(*transition)

    def update(self, state, action, reward, next_state, done):
        i, j = self.si[state], self.ai[action]
        target = reward if done else reward + self.gamma*self.Q[self.si[next_state]].max()
        self.Q[i, j] += self.alpha*(target-self.Q[i, j])

    def get_q_value(self, state, action):
        return float(self.Q[self.si[state], self.ai[action]])

    def get_policy(self, state):
        return self.actions[int(np.argmax(self.Q[self.si[state]]))]

    def choose_action(self, state):
        return self.rng.choice(self.actions) if self.rng.random() < self.epsilon else self.get_policy(state)
