"""Problem 3 configurations. The selected variant is saved in each checkpoint."""
from dataclasses import dataclass, field
import os

VARIANTS = ("preln", "rope", "swiglu", "lr", "dropout", "combined")

@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    variant: str = field(default_factory=lambda: os.environ.get("HW8_VARIANT", "combined"))
    dropout: float | None = None

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"Unknown refinement: {self.variant}")
        if (self.vocab_size, self.block_size) != (512, 128):
            raise ValueError("Keep the official tokenizer and context length.")
        if min(self.n_layer, self.n_head, self.n_embd) < 1 or self.n_embd % self.n_head:
            raise ValueError("Invalid model dimensions.")
        if self.rope and (self.n_embd // self.n_head) % 2:
            raise ValueError("RoPE requires an even head dimension.")
        if self.dropout is None:
            object.__setattr__(self, "dropout", 0.05 if self.variant in ("dropout", "combined") else 0.1)
        if not 0 <= self.dropout < 1:
            raise ValueError("Invalid dropout.")

    @property
    def pre_norm(self):
        return self.variant in ("preln", "combined")

    @property
    def rope(self):
        return self.variant in ("rope", "combined")

    @property
    def swiglu(self):
        return self.variant in ("swiglu", "combined")

    @property
    def hidden_size(self):
        # Round down to a multiple of 8 and keep approximately the GELU MLP's
        # parameter count: 3*d*h ~= 2*d*(4*d).
        return max(8, (8 * self.n_embd // 3) // 8 * 8)

    def expected_parameters(self):
        d, h = self.n_embd, self.hidden_size
        attention = 4*d*d + 4*d
        norms = 4*d
        mlp = 3*d*h + 2*h + d if self.swiglu else 8*d*d + 5*d
        positions = 0 if self.rope else self.block_size*d
        final_norm = 2*d if self.pre_norm else 0
        return self.vocab_size*d + positions + self.n_layer*(attention+norms+mlp) + final_norm
