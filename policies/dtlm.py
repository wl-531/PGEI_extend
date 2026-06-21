"""Full DTLM policy.

The paper-facing DTLM uses expiry-informed GDSF eviction. The older
vanilla-GDSF eviction variant is kept as DTLMVanillaGDSF for ablation only.
"""

from policies.dtlm_ei import DTLMExpInf
from policies.dtlm_vanilla_gdsf import DTLMVanillaGDSF, DTLMVanillaGDSFPolicy

DTLM = DTLMExpInf

# Backward-compatible name for code that imports the old base class directly.
DTLMPolicy = DTLMVanillaGDSFPolicy

__all__ = ["DTLM", "DTLMExpInf", "DTLMPolicy", "DTLMVanillaGDSF", "DTLMVanillaGDSFPolicy"]
