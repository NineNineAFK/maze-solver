import numpy as np
import random
from .actions import Actions

class SARSAAgent:
    def __init__(self, state_size, action_size, learning_rate=0.1, discount_factor=0.99, 
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table
        self.q_table = np.zeros((state_size, action_size))
        
    def act(self, state, training=True):
        """Choose action using epsilon-greedy policy"""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)  # Explore
        else:
            return np.argmax(self.q_table[state])  # Exploit
    
    def learn(self, state, action, reward, next_state, next_action, done):
        """Update Q-table using SARSA update rule"""
        current_q = self.q_table[state, action]
        
        if done:
            target_q = reward
        else:
            target_q = reward + self.discount_factor * self.q_table[next_state, next_action]
        
        # SARSA update
        self.q_table[state, action] = current_q + self.learning_rate * (target_q - current_q)
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def get_policy(self):
        """Get the current policy (best action for each state)"""
        return np.argmax(self.q_table, axis=1)
    
    def save_q_table(self, filename):
        """Save Q-table to file"""
        np.save(filename, self.q_table)
    
    def load_q_table(self, filename):
        """Load Q-table from file"""
        self.q_table = np.load(filename)