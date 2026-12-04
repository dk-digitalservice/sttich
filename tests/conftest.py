# Hypothesis profiles (docs/architecture/testing.md): "gate" for every run,
# "strength" for a thorough run (HYPOTHESIS_PROFILE=strength).
# deadline=None: tests may run on a machine that also serves sttich, a
# per-example time limit would just be noise there.
import os

from hypothesis import settings

settings.register_profile("gate", deadline=None)
settings.register_profile("strength", max_examples=2000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "gate"))
