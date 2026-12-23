"""DEFT joint fault sampling and its effects (no GPU)."""

import numpy as np

from isaac_cells.faults import FAULT_MODELS, deft, merge

LO, HI = np.full(6, -2 * np.pi), np.full(6, 2 * np.pi)


def test_joint_count_follows_deft_halving():
    rng = np.random.default_rng(0)
    counts = np.bincount([deft.joint_count(rng, 6) for _ in range(20000)], minlength=7)[1:] / 20000
    assert abs(counts[0] - 0.5 / (1 - 0.5**6)) < 0.02 and abs(counts[1] / counts[0] - 0.5) < 0.05


def test_sampled_faults_shrink_range_and_speed_to_a_tenth_to_a_half():
    rng = np.random.default_rng(1)
    for _ in range(200):
        p = deft.sample(rng, LO, HI, kinds=deft.KINDS)
        for f in p["joints"]:
            if "lower" in f:
                share = (f["upper"] - f["lower"]) / (HI[f["joint"]] - LO[f["joint"]])
                assert 0.1 <= share <= 0.5 and LO[f["joint"]] <= f["lower"] < f["upper"] <= HI[f["joint"]]
            if "velocity_scale" in f:
                assert 0.1 <= f["velocity_scale"] <= 0.5


def test_effects_and_merge_keep_per_joint_scales():
    p = {
        "n": 6,
        "joints": [{"joint": 1, "kind": "locked"}, {"joint": 2, "kind": "velocity", "velocity_scale": 0.3}],
    }
    e = FAULT_MODELS["joint_fault"](p)
    assert e["lock_joints"] == [1] and e["joint_velocity_scale"] == [1.0, 1.0, 0.3, 1.0, 1.0, 1.0]
    both = merge([e, {"joint_velocity_scale": 0.5}])
    assert np.allclose(both["joint_velocity_scale"], [0.5, 0.5, 0.15, 0.5, 0.5, 0.5])
