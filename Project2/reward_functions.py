def default_reward(state, next_state, reward, terminated):
    # normal MountainCar reward (-1 every step)
    return reward


def momentum_reward(state, next_state, reward, terminated):
    velocity = next_state[1]
    return reward + 10 * abs(velocity)


def position_reward(state, next_state, reward, terminated):
    position = next_state[0]
    return reward + 0.5 * (position + 1.2) / 1.8


REWARD_FUNCTIONS = {
    "default": default_reward,
    "momentum": momentum_reward,
    "position": position_reward,
}
