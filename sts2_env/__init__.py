"""STS2 headless combat simulator for RL training.

Eagerly import sub-packages that register classes into shared registries
(powers, cards) so consumers don't see empty registries depending on import
order. Without this, ``creature.apply_power(SLIPPERY, 9)`` would silently
no-op for any caller that loaded a sub-module of ``sts2_env`` before
``sts2_env.powers`` was reached.
"""

from sts2_env import powers as _powers  # noqa: F401  (triggers power registry)
from sts2_env import cards as _cards    # noqa: F401  (triggers card registry)
