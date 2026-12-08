"""Shared fixtures. Everything runs offline on synthetic recordings written to a temporary
data directory; no dataset, robot or language model is needed."""

from __future__ import annotations

import pytest

from fg.core.config import load_config, load_topology

SYNTH = [f"synthetic/ep-{k}" for k in range(8)]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("fg-data")


@pytest.fixture(scope="session")
def cfg(data_dir):
    return load_config(overrides={"paths": {"data_dir": str(data_dir)}, "lockstep": True,
                                  "stage": {"workers": 1}})


@pytest.fixture(scope="session")
def topology(cfg):
    return load_topology(cfg.topology)


@pytest.fixture(scope="session")
def episodes(cfg):
    """Eight 20 s synthetic recordings."""
    from fg.harness.synth import write_synthetic

    for k, name in enumerate(SYNTH):
        write_synthetic(cfg, name, duration=20.0, seed=10 + k)
    return SYNTH


@pytest.fixture(scope="session")
def trained(cfg, topology, episodes):
    """Calibration, anomaly models and the discriminator, fitted on the training split."""
    from fg.harness.training import train

    return train(cfg, topology, kinds=("calibration", "anomaly", "discriminator"), eval_share=0.4)


@pytest.fixture(scope="session")
def held_out(cfg, trained):
    from fg.harness.training import held_out_episodes

    names = held_out_episodes(cfg)
    assert names, "the split left no evaluation recording"
    return names
