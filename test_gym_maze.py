import gymnasium as gym
import gym_maze

print("Testing gym_maze with Gymnasium...")

# List available gym_maze environments
print("Available gym_maze environments:")
try:
    envs = [env_id for env_id in gym.envs.registry.env_specs if 'maze' in env_id.lower()]
    if envs:
        for env_id in envs:
            print(f"  - {env_id}")
    else:
        print("  No maze environments found in registry")
except Exception as e:
    print(f"Error listing environments: {e}")

# Try to create a maze environment
env_names = ['maze-v0', 'maze-random-5x5-v0', 'maze-sample-5x5-v0', 'maze-random-10x10-v0']

for env_name in env_names:
    try:
        print(f"\nTrying to create {env_name}...")
        env = gym.make(env_name)
        print(f"✓ Successfully created {env_name}!")
        print(f"  Action space: {env.action_space}")
        print(f"  Observation space: {env.observation_space}")
        
        # Test a few steps
        state, info = env.reset()
        print(f"  Initial state: {state}")
        
        for i in range(3):
            action = env.action_space.sample()
            next_state, reward, done, truncated, info = env.step(action)
            print(f"  Step {i+1}: action={action}, state={next_state}, reward={reward}, done={done}")
            if done or truncated:
                print("  Episode ended!")
                break
        break
        
    except Exception as e:
        print(f"✗ Failed to create {env_name}: {e}")

print("\nTest completed!")