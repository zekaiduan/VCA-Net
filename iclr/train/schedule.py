
import torch


def is_adaptation_parameter(name):
    return name.startswith(('predictor.', 'fusion.feature_projection.',
                            'fusion.pools.', 'fusion.agent_pool.', 'fusion.agent_adapter.'))


def set_trainable(model, phase, epoch, config):
    frozen = phase == 'finetune' and epoch < config.freeze_representation_epochs
    for name, parameter in model.named_parameters():
        active = not frozen or is_adaptation_parameter(name)
        if phase == 'basic' and name.startswith(('fusion.feature_projection.', 'fusion.agent_pool.', 'fusion.agent_adapter.')):
            active = False
        parameter.requires_grad_(active)
    return frozen


def make_optimizer(model, phase, config):
    groups = [[], []]
    for name, p in model.named_parameters():
        groups[0 if is_adaptation_parameter(name) else 1].append(p)
    multiplier = config.representation_lr_multiplier if phase == 'finetune' else 1.
    return torch.optim.AdamW([
        {'params': groups[0], 'lr': config.learning_rate, 'name': 'adaptation'},
        {'params': groups[1], 'lr': config.learning_rate * multiplier, 'name': 'representation'},
    ], weight_decay=config.weight_decay)


class EarlyStop:
    def __init__(self, patience, min_delta):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.bad_epochs = float('inf'), 0

    def update(self, loss):
        if loss < self.best - self.min_delta:
            self.best, self.bad_epochs = loss, 0
        else:
            self.bad_epochs += 1
        return self.patience > 0 and self.bad_epochs >= self.patience
