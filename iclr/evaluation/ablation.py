
from dataclasses import replace

VARIANTS = ("full", "without_format_gate", "without_agent_features", "without_cmca",
            "without_venue_weights", "without_verification", "without_rule_override", "without_prototype_loss")

def configure_variant(name, model_config, loss_config):
    if name not in VARIANTS:
        raise ValueError(f"Unknown ablation: {name}")
    changes = {"without_agent_features": {"use_agent_features": False},
               "without_cmca": {"use_cross_attention": False},
               "without_venue_weights": {"use_venue_weights": False},
               "without_rule_override": {"use_rule_override": False}}
    losses = {"without_verification": {"verification": 0.}, "without_prototype_loss": {"prototype": 0.}}
    return replace(model_config, **changes.get(name, {})), replace(loss_config, **losses.get(name, {})), name != "without_format_gate"
