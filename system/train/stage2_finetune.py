
from .trainer import fit, TrainConfig


def finetune(rows, init_checkpoint, checkpoint_path, train_config=None, loss_config=None):
    config = train_config or TrainConfig(epochs=10, learning_rate=3e-5, prototype_steps=0)
    return fit(rows, checkpoint_path, train_config=config, loss_config=loss_config,
               phase="finetune", init_checkpoint=init_checkpoint)


__all__ = ["finetune", "fit", "TrainConfig"]
