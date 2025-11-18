import numpy as np
import matplotlib.pyplot as plt
from custom_maze_env import MazeEnv
from agent.q_learning import QLearningAgent
from agent.actions import get_action_name

def main():
    print("=== Q-Learning Maze Solver ===")
    
    # Create environment
    env = MazeEnv(size=8, wall_probability=0.15)
    print(f"Created {env.size}x{env.size} maze")
    
    # Create Q-Learning agent
    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    
    print("Starting training...")
    
    # Training
    episodes = 1000
    scores = []
    successful_episodes = 0
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        max_steps = 200
        
        while steps < max_steps:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if done:
                successful_episodes += 1
                break
        
        scores.append(total_reward)
        
        if episode % 100 == 0:
            avg_score = np.mean(scores[-100:])
            success_rate = (successful_episodes / (episode + 1)) * 100
            print(f"Episode {episode:4d} | Avg Score: {avg_score:7.2f} | "
                  f"Success Rate: {success_rate:5.1f}% | Epsilon: {agent.epsilon:.3f}")
    
    print(f"\nTraining completed!")
    print(f"Final success rate: {(successful_episodes / episodes) * 100:.1f}%")
    
    # Plot training results
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(scores)
    plt.title('Q-Learning Training Progress')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True)
    
    # Plot moving average
    window = 100
    moving_avg = [np.mean(scores[i:i+window]) for i in range(len(scores)-window)]
    plt.subplot(1, 2, 2)
    plt.plot(moving_avg)
    plt.title(f'Moving Average (window={window})')
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('q_learning_training_results.png', dpi=300, bbox_inches='tight')
    plt.close()  # Close the plot to continue
    print("Training plot saved as 'q_learning_training_results.png'")
    
    # Test the trained agent
    print("\n=== Testing Trained Agent ===")
    test_episodes = 1
    
    for test in range(test_episodes):
        print(f"\nTest Episode {test + 1}:")
        state = env.reset()
        env.render()
        
        steps = 0
        max_steps = 50
        
        while steps < max_steps:
            action = agent.act(state, training=False)
            print(f"Step {steps + 1}: Action = {get_action_name(action)}")
            
            state, reward, done, _ = env.step(action)
            env.render()
            
            steps += 1
            
            if done:
                print(f"🎉 Goal reached in {steps} steps!")
                break
        
        if not done:
            print("❌ Goal not reached within step limit")
        else:
            print("\n🎯 Agent successfully demonstrated the learned optimal policy!")
        
        # No pause needed for single test episode
    
    # Save the trained model
    agent.save_q_table('q_learning_model.npy')
    print("Model saved as 'q_learning_model.npy'")

if __name__ == "__main__":
    main()