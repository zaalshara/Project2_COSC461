import torch
import torch.nn as nn 
#nn Neural Network
#Linear and Relu are parts of nn to help AI learn


#Deep Q-Network for MountainCar environment
class DQN(nn.Module):

    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

        # Position is about -1.2..0.6 but velocity only -0.07..0.07.
        # Rescale both to roughly -1..1 so the network can "see" velocity.
        self.register_buffer("state_center", torch.tensor([-0.3, 0.0]))
        self.register_buffer("state_scale", torch.tensor([0.9, 0.07]))

    def forward(self, state):
        return self.network((state - self.state_center) / self.state_scale)