import numpy as np
import matplotlib.pyplot as plt
from custom_maze_env import MazeEnv
from agent.q_learning import QLearningAgent
from agent.sarsa import SARSAAgent

def train_agent(agent_class, env, episodes=1000):
    """Train an agent and return training scores"""
    agent = agent_class(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    
    scores = []
    successful_episodes = 0
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        max_steps = 200
        
        if agent_class == SARSAAgent:
            action = agent.act(state)
        
        while steps < max_steps:
            if agent_class == QLearningAgent:
                action = agent.act(state)
                next_state, reward, done, _ = env.step(action)
                agent.learn(state, action, reward, next_state, done)
            else:  # SARSA
                next_state, reward, done, _ = env.step(action)
                next_action = agent.act(next_state) if not done else None
                agent.learn(state, action, reward, next_state, next_action, done)
                action = next_action
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if done:
                successful_episodes += 1
                break
        
        scores.append(total_reward)
    
    return scores, agent, (successful_episodes / episodes) * 100

def main():
    print("=== Comparing Q-Learning vs SARSA ===")
    
    # Create environment
    env = MazeEnv(size=8, wall_probability=0.15)
    
    print("Training Q-Learning agent...")
    q_scores, q_agent, q_success_rate = train_agent(QLearningAgent, env, 1000)
    
    print("Training SARSA agent...")
    sarsa_scores, sarsa_agent, sarsa_success_rate = train_agent(SARSAAgent, env, 1000)
    
    print(f"\nResults:")
    print(f"Q-Learning Success Rate: {q_success_rate:.1f}%")
    print(f"SARSA Success Rate: {sarsa_success_rate:.1f}%")
    
    # Plot comparison
    plt.figure(figsize=(15, 5))
    
    # Raw scores
    plt.subplot(1, 3, 1)
    plt.plot(q_scores, label='Q-Learning', alpha=0.7)
    plt.plot(sarsa_scores, label='SARSA', alpha=0.7)
    plt.title('Training Progress')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.legend()
    plt.grid(True)
    
    # Moving averages
    window = 100
    q_moving_avg = [np.mean(q_scores[i:i+window]) for i in range(len(q_scores)-window)]
    sarsa_moving_avg = [np.mean(sarsa_scores[i:i+window]) for i in range(len(sarsa_scores)-window)]
    
    plt.subplot(1, 3, 2)
    plt.plot(q_moving_avg, label='Q-Learning')
    plt.plot(sarsa_moving_avg, label='SARSA')
    plt.title(f'Moving Average (window={window})')
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    plt.legend()
    plt.grid(True)
    
    # Success rates
    plt.subplot(1, 3, 3)
    algorithms = ['Q-Learning', 'SARSA']
    success_rates = [q_success_rate, sarsa_success_rate]
    plt.bar(algorithms, success_rates, color=['blue', 'orange'])
    plt.title('Final Success Rates')
    plt.ylabel('Success Rate (%)')
    plt.grid(True, axis='y')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()