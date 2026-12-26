"""The direct comparison uses model geometry, without time-derived overrides."""
import pytest

from scripts import run_issue5_direct as direct
from supernode_sim.fidelity_kernels import KernelEstimator
from supernode_sim.training_fidelity import load_fidelity_study, run_training_fidelity


@pytest.mark.parametrize("mode", direct.MODES)
def test_forward_study_has_no_observations_or_service_overrides(mode, monkeypatch):
    original = direct.read_data

    def read_manifest_only(path):
        assert path.suffix == ".yaml"
        return original(path)

    monkeypatch.setattr(direct, "read_data", read_manifest_only)
    for seq in direct.LENGTHS:
        study = load_fidelity_study(direct.manifest(mode, seq))
        assert study.sequence_length == 2 * study.local_sequence_length == seq
        assert not study.hardware.calibrated_efficiencies
        assert study.ascend is None or not study.ascend.kernels
        op = study.operator_model
        if mode == "legacy":
            assert op is None
        else:
            assert not op.rules and not op.auxiliary_per_layer and op.adam_effective_Bps is None
            assert op.moe.rows is None and op.calibration_scope is None
        if mode == "bf16":
            rates = KernelEstimator(study)
            assert rates.peak["bf16"] * rates.efficiency == pytest.approx(216e12)
            assert (op.weight_dtype, op.gradient_dtype) == ("bf16", "fp32")


def test_storage_control_only_changes_storage_and_communication():
    control, target = [run_training_fidelity(direct.manifest(m, 8192), ["L4"])["cases"]
                       for m in ("bf16_compute", "bf16")]
    for old, new in zip(control, target, strict=True):
        assert old["operator_service_s"] == pytest.approx(new["operator_service_s"])
        assert new["workload"]["effective_tokens"] == 32768
        assert new["hbm_peak_bytes"] > old["hbm_peak_bytes"]
        for name, factor in (("fsdp_ag_dense", 2 / (1 + 1/32)), ("fsdp_rs_dense", 2),
                             ("ep_dispatch_combine", 1)):
            assert new["comm_by_collective"][name]["su_bytes"] == pytest.approx(
                old["comm_by_collective"][name]["su_bytes"] * factor)


def test_native_ablation_changes_only_checkpointing():
    on = direct.native_config(8192, 1, True)
    off = direct.native_config(8192, 1, False)
    assert on["execution"]["features"].pop("activation_checkpointing") is True
    assert off["execution"]["features"].pop("activation_checkpointing") is False
    assert on == off
