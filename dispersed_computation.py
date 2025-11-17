import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
import random
from collections import deque
import matplotlib.pyplot as plt

gym.register(
    id='UAV_track_trail_urban_transit',
    entry_point='dispersed_computation:UAVtrackEnv',
)

# ==============================
# Rede Neural Q (Q-Network)
# ==============================
class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=64):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ==============================
# Buffer de Replay
# ==============================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)

# ==============================
# Ambiente Simulado UAVtrack
# ==============================
class UAVtrackEnv(gym.Env):
    def __init__(self, number_tasks, number_users, number_nodes, computing_resource=100.0, maximum_nodes_one_task=3, maximum_energy=100.0):
        super(UAVtrackEnv, self).__init__()
        self.current_step = 0
        self.number_tasks = number_tasks
        self.actual_number_tasks = number_tasks
        self.number_users = number_users
        self.number_nodes = number_nodes
        self.energy_consumption = maximum_energy
        
        self.computing_resource = computing_resource
        self.maximum_nodes_one_task = maximum_nodes_one_task

        self.given_resources = np.zeros((number_tasks, number_nodes))
        self.node_task = np.zeros((number_tasks, number_nodes))
        self.reset()
        
        low = np.concatenate([np.array([0]), np.zeros(self.number_nodes), np.zeros(self.number_tasks)])
        high = np.concatenate([np.array([self.energy_consumption]), self.resources_valors, np.repeat(self.maximum_nodes_one_task, self.number_tasks)])

        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = gym.spaces.MultiDiscrete(np.repeat(number_tasks + 1, number_nodes))
        
    def get_state(self):
        self.available_resource = self.resources_valors - self.minimun_resource
        self.offloaded_nodes = np.repeat(self.maximum_nodes_one_task, self.actual_number_tasks) - self.nodes_in_task
        
        state = np.concatenate([np.array([self.energy_consumption]), np.array(self.available_resource).flatten(),  np.array(self.offloaded_nodes).flatten()]).astype(np.float32)
        return state
    
    def step(self, action):
        # Energia consumida: proporcional ao offload
        energy_used = np.sum(action) * 0.5
        
        # Atualiza estado
        self.energy_consumption = max(0, self.energy_consumption - energy_used)
        self.current_action += action
        
        # Novas tarefas chegam
        self.actual_number_tasks += np.random.randint(0, 4)
        self.actual_number_tasks = np.clip(self.actual_number_tasks, 0, self.number_tasks)
        
        self.current_step += 1
        done = self.current_step >= 100 or self.energy_consumption <= 0
        
        # Reward: negativo proporcional ao consumo de energia (minimizar!)
        reward = -energy_used
        if self.energy_consumption <= 0:
            reward -= 100  # penalidade por falha
        
        # Indicação de término do episódio
        terminated = bool(done)
        truncated = False
        return self.get_state(), reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        # Configurações iniciais
        self.current_action = np.zeros(self.number_nodes)
        self.resources_valors = np.repeat(self.computing_resource, self.number_nodes)
        self.minimun_resource = np.sum(self.given_resources * self.node_task, axis=0)
        self.nodes_in_task = np.sum(self.node_task, axis=1)
        self.energy_consumption = random.uniform(10, 30)
    
        return self.get_state(), {}

# ==============================
# Agente Maestro do UAVtrack
# ==============================
class ConductorAgent:
    def __init__(self, state_size, action_size, 
                 lr=1e-3, gamma=0.99, 
                 buffer_size=10000, batch_size=64, tau=1e-3):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau 

        # Configurando redes Q
        self.q_network = QNetwork(state_size, action_size)
        self.target_network = QNetwork(state_size, action_size)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = ReplayBuffer(buffer_size)
        self.t_step = 0 

    def step(self, state, action, reward, next_state, done):
        # Armazena experiência
        self.memory.push(state, action, reward, next_state, done)

        # Atualiza sempre depois de 'update_every' passos
        self.t_step = (self.t_step + 1) % 4
        if self.t_step == 0:
            if len(self.memory) > self.batch_size:
                experiences = self.memory.sample(self.batch_size)
                self.learn(experiences)

    def act(self, state, eps=0.0):
        state = torch.from_numpy(state).float().unsqueeze(0)
        self.q_network.eval()
        action_values = self.q_network(state)
        self.q_network.train()

        # ε-greedy
        if random.random() > eps:
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))

    def learn(self, experiences):
        states, actions, rewards, next_states, dones = experiences

        states = torch.from_numpy(states).float()
        actions = torch.from_numpy(actions).long().unsqueeze(1)
        rewards = torch.from_numpy(rewards).float().unsqueeze(1)
        next_states = torch.from_numpy(next_states).float()
        dones = torch.from_numpy(dones.astype(np.uint8)).float().unsqueeze(1)

        # Seleção com Q-network e valiação com Target 
        next_actions = self.q_network(next_states).detach().max(1)[1].unsqueeze(1)
        Q_targets_next = self.target_network(next_states).detach().gather(1, next_actions)
        Q_targets = rewards + (self.gamma * Q_targets_next * (1 - dones))
        Q_expected = self.q_network(states).gather(1, actions)

        # Loss
        loss = F.mse_loss(Q_expected, Q_targets)

        # Otimização
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Soft Update da Target Network
        for target_param, local_param in zip(self.target_network.parameters(), 
                                            self.q_network.parameters()):
            target_param.data.copy_(self.tau * local_param.data + (1.0 - self.tau) * target_param.data)


# ==============================
# Treinamento Principal
# ==============================
def train_network():
    
    env = gym.make('UAV_track_trail_urban_transit', number_tasks=10, number_users=5, number_nodes=3)
    state_size = env.observation_space.shape[0]
    action_space = env.action_space
    action_size = int(np.prod(action_space.nvec))

    agent = ConductorAgent(state_size, action_size)

    scores = []
    scores_window = deque(maxlen=100)
    eps = 1.0

    for i_episode in range(1, 60000 + 1):
        # Gymnasium reset returns (obs, info)
        reset_out = env.reset()
        if isinstance(reset_out, tuple) and len(reset_out) >= 1:
            state = reset_out[0]
        else:
            state = reset_out
        score = 0
        for k in range(env.unwrapped.number_tasks):
            action = agent.act(state, eps)
            step_out = env.step(action)
            
            # Support Gymnasium (5-tuple) and older Gym (4/3-tuple) formats
            next_state, reward, terminated, truncated, _ = step_out
            done = bool(terminated or truncated)

            agent.step(state, action, reward, next_state, done)
            state = next_state
            score += reward
            if done:
                break

        scores_window.append(score)
        scores.append(score)
        eps = max(0.01, 0.995 * eps)

        print(f'\rEpisode {i_episode}\tAverage Score: {np.mean(scores_window):.2f}', end="")
        if i_episode % 10 == 0:
            print(f'\rEpisode {i_episode}\tAverage Score: {np.mean(scores_window):.2f}')

        if np.mean(scores_window) >= 195.0:
            print(f'\nEnvironment solved in {i_episode} episodes!')
            break

    # Salvar modelo
    torch.save(agent.q_network.state_dict(), 'uav_track.pth')
    return scores


# Entrada do Programa
def main():    
    scores = train_network()
    # Enhanced plotting: raw scores, moving average, rolling std shading, best-episode marker
    if len(scores) == 0:
        print("No scores to plot")
        return

    # Ignore zero scores (often placeholders) and compute a positive performance metric
    window = 1000
    scores_arr = np.array(scores, dtype=np.float32)

    # Filter out exact zeros
    mask = scores_arr != 0.0
    if mask.sum() == 0:
        print("All scores are 0.0 — nothing to plot")
        return

    filtered_scores = scores_arr[mask]
    # Convert to a positive performance metric: invert the (negative) reward so higher is better
    perf = -filtered_scores

    # moving average (valid) and rolling std aligned to the same indices (on filtered data)
    if len(perf) >= window:
        ma = np.convolve(perf, np.ones(window) / window, mode='valid')
        std = np.array([perf[max(0, i - window + 1):i + 1].std() for i in range(len(perf))], dtype=np.float32)
        std_ma = std[window - 1:]
        ma_x = np.arange(window - 1, len(perf))
    else:
        ma = perf
        std_ma = np.zeros_like(ma)
        ma_x = np.arange(len(perf))

    fig, ax = plt.subplots(figsize=(10, 6))
    # plot filtered positive performance
    ax.plot(ma_x, ma, color='tab:orange', lw=2, label=f'{window}-episode moving avg')
    if std_ma.size:
        ax.fill_between(ma_x, ma - std_ma, ma + std_ma, color='tab:orange', alpha=0.15, label='±1 std')

    # best episode marker (map back to original episode index)
    filtered_indices = np.nonzero(mask)[0]
    best_filtered_idx = int(np.argmax(perf))
    best_original_idx = int(filtered_indices[best_filtered_idx])
    best_score = float(perf[best_filtered_idx])
    ax.scatter([best_filtered_idx], [best_score], color='red', zorder=5, label=f'Best (orig ep {best_original_idx})')
    ax.annotate(f'{best_score:.2f}', xy=(best_filtered_idx, best_score), xytext=(best_filtered_idx, best_score + 0.05 * (max(perf) - min(perf) + 1)), arrowprops=dict(arrowstyle='->'), fontsize=9)

    ax.set_xlabel('Episode')
    ax.set_ylabel('Energy Consumption')
    ax.set_title('Training Progress')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left')
    plt.tight_layout()

    # save figure with timestamp
    try:
        from datetime import datetime
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        fname = f'training_progress_{ts}.png'
        fig.savefig(fname, dpi=150)
        print(f'Plot saved to {fname}')
    except Exception:
        pass

    plt.show()

if __name__ == "__main__":
    main()