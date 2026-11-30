from dataclasses import dataclass

@dataclass
class ModelConfig:
    text_dim: int = 768
    image_dim: int = 768
    table_dim: int = 768
    d_model: int = 256
    heads: int = 8
    dropout: float = 0.0
    use_agent_features: bool = True
    use_cross_attention: bool = True
    use_venue_weights: bool = True
    use_rule_override: bool = True
    constraint_head: str = "learned"
    content_pooling: str = "mean"
    content_agent_features: bool = False
    fusion_mode: str = "gated"

    def __post_init__(self):
        if self.fusion_mode not in {"gated", "normalized", "residual"}:
            raise ValueError("fusion_mode must be gated, normalized or residual.")
        if self.content_pooling not in {"mean", "attention"}:
            raise ValueError("content_pooling must be mean or attention.")
        if self.content_agent_features and not self.use_agent_features:
            raise ValueError("Content Agent features require use_agent_features.")
        if self.constraint_head not in {"legacy", "learned"}:
            raise ValueError("constraint_head must be legacy or learned.")
        if min(self.text_dim, self.image_dim, self.table_dim, self.d_model, self.heads) <= 0:
            raise ValueError("All dimensions must be positive.")
        if self.d_model % self.heads or not 0 <= self.dropout < 1:
            raise ValueError("d_model must divide heads; dropout must be in [0,1).")
