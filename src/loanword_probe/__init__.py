"""Loanword vs. native-word representational probing in ~8B language models.

Pipeline: ConLoan contrastive pairs -> token-span alignment -> residual-stream
activation extraction -> layer-wise linear probing + similarity metrics.
"""

__version__ = "0.1.0"
