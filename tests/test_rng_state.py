import random

import numpy as np
import torch

from thyrovision.training import _rng_state, _set_rng_state


def test_rng_state_roundtrip_on_cpu():
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    state = _rng_state()
    expected = (random.random(), np.random.rand(), torch.rand(1).item())
    _set_rng_state(state)
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected


def test_rng_state_has_no_cuda_entry_without_cuda():
    if not torch.cuda.is_available():
        assert _rng_state()["cuda"] is None


def test_old_checkpoint_without_cuda_key_loads():
    state = _rng_state()
    del state["cuda"]
    _set_rng_state(state)
