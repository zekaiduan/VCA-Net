
from .trainer import fit, TrainConfig


def train_basic(rows, checkpoint_path, model_config=None, train_config=None, loss_config=None):
    return fit(rows, checkpoint_path, model_config, train_config, loss_config, phase="basic")
