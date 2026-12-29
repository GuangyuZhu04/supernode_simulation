"""Source-level TorchTitan work accounting, independent of measured timings."""
import pytest

from torchtitan_v41_flash.framework import work
from torchtitan_v41_flash.model import Job


def test_chunked_loss_splits_local_logits_and_syncs_once():
    job = Job((2, 3), 8192, True)
    whole, split = (work(job, chunks=n, divide=True) for n in (1, 8))
    assert split["head_chunk_tokens"] == 512
    assert split["head_gemm_calls"] == 8 * 3  # forward, dX, dW
    assert split["logits_bf16_bytes"] == 512 * 129280 * 2
    assert split["logits_fp32_bytes"] == 512 * 129280 * 4
    assert split["hidden_grad_bytes"] == whole["hidden_grad_bytes"] == 4096 * 5120 * 4
    assert split["head_syncs"] == whole["head_syncs"] == 1
    assert split["fsdp_rs_calls"] == whole["fsdp_rs_calls"] == 4
    assert split["fsdp_ag_calls"] == whole["fsdp_ag_calls"] == 8
    for field in ("logits_bf16_bytes", "logits_fp32_bytes", "head_chunk_tokens"):
        assert whole[field] == 8 * split[field]


@pytest.mark.parametrize("chunks", [0, -1, 3, 8192])
def test_loss_chunk_count_must_divide_the_local_sequence(chunks):
    with pytest.raises(ValueError):
        work(Job((2,), 8192, True), chunks=chunks, divide=True)


@pytest.mark.parametrize("ids", [(0,), (20, 24)])
def test_single_rank_expert_shards_still_have_local_traffic(ids):
    job = Job(ids, 6144, True)
    normal, copy_only = (work(job, chunks=8, divide=d) for d in (True, False))
    owned = len(ids) * 3 * 48 * 2304 * 5120
    assert normal["expert_local_bytes"] == owned * (20 + 6 + 16 + 12)
    assert copy_only["expert_local_bytes"] == owned * (20 + 6 + 8 + 12)
    assert normal["divide_bytes"] == 8 * owned
    assert copy_only["divide_bytes"] == 0
    for ledger in (normal, copy_only):
        assert ledger["expert_local_bytes"] == sum(
            ledger[name] for name in ("prepare_bytes", "pack_bytes", "divide_bytes", "copy_bytes", "clip_bytes")
        )
    assert normal["expert_remote_bytes"] == copy_only["expert_remote_bytes"] == 0
    assert normal["prefetch_edges"] == 2 * (len(ids) + 1)
    assert normal["fsdp_ag_calls"] == 2 * (len(ids) + 2)
    assert normal["fsdp_rs_calls"] == len(ids) + 2
    assert 0 < normal["prefetch_bytes"] < normal["ag_bytes"]
    assert normal["ag_bytes"] == normal["rs_bytes"] == 4 * normal["dense_params"] * 7 / 8
    for name in ("fsdp_ag_calls", "fsdp_rs_calls", "ep_activation_bytes", "cp_calls"):
        assert normal[name] == copy_only[name]


def test_full_ac_only_replays_decoder_work():
    on, off = (work(Job((2,), 8192, ac), chunks=8, divide=True) for ac in (True, False))
    for name in ("head_gemm_calls", "head_syncs", "hidden_grad_bytes", "fsdp_ag_calls",
                 "fsdp_rs_calls", "prefetch_edges", "expert_local_bytes"):
        assert on[name] == off[name]
    for name in ("mhc_work", "norm_work", "ep_activation_bytes", "cp_window_bytes"):
        assert on[name] > off[name] > 0
    # A single Full block replays both mHC sublayers and its ratio-2 local
    # compressor/index norms. Final collapse and final norm stay outside AC.
    assert on["mhc_work"] - off["mhc_work"] == 2 * 4096 * 4 * 5120
    assert on["norm_work"] - off["norm_work"] == 4096 * (2 * 5120 + 1280 + 512) + 2048 * (512 + 128)
    assert (on["grouped_mm_calls"], off["grouped_mm_calls"]) == (12, 9)
    assert (on["ep_calls"], off["ep_calls"]) == (11, 7)
    for ledger, forwards in ((on, 2), (off, 1)):
        # Count exchange is no-grad. Scores and dispatch/combine also run backward.
        assert ledger["ep_count_calls"] == forwards
        assert ledger["split_d2h_copies"] == 2 * forwards
        assert ledger["ep_score_calls"] == forwards + 1
        assert ledger["ep_activation_calls"] == 2 * (forwards + 1)
        assert ledger["ep_calls"] == sum(ledger[k] for k in
                                         ("ep_count_calls", "ep_score_calls", "ep_activation_calls"))
        assert ledger["ep_activation_bytes"] == ledger["ep_activation_calls"] * 4096 * 6 * 5120 * 2 * 7 // 8


@pytest.mark.parametrize("ac,passes", [(True, 3), (False, 2)])
def test_cp_window_compression_and_index_have_distinct_consumers(ac, passes):
    def ledger(*ids):
        return work(Job(ids, 8192, ac), chunks=8, divide=True)

    window, full, reuse = ledger(0), ledger(2), ledger(2, 3)
    source, reindex = ledger(20), ledger(20, 24)
    assert window["cp_calls"] == passes
    assert window["cp_compressed_bytes"] == window["cp_index_bytes"] == window["cp_restore_calls"] == 0
    assert source["cp_calls"] == full["cp_calls"] == 4 * passes
    assert reuse["cp_calls"] == 6 * passes
    assert reindex["cp_calls"] == 7 * passes
    assert full["cp_restore_calls"] == reuse["cp_restore_calls"] == passes
    assert source["cp_restore_calls"] == reindex["cp_restore_calls"] == passes
    assert full["cp_window_bytes"] == passes * 127 * 512 * 2 // 2
    assert reuse["cp_window_bytes"] == reindex["cp_window_bytes"] == 2 * full["cp_window_bytes"]
    assert source["cp_compressed_bytes"] == 2 * full["cp_compressed_bytes"] > 0
    assert reuse["cp_compressed_bytes"] == 2 * full["cp_compressed_bytes"]
    assert reuse["cp_index_bytes"] == full["cp_index_bytes"] > 0
    assert reindex["cp_index_bytes"] == 2 * source["cp_index_bytes"] > 0


def test_shorter_sequences_reduce_activation_volume_but_not_update_or_halo():
    short, long = (work(Job((2, 3), seq, True), chunks=8, divide=True) for seq in (4096, 8192))
    for name in ("expert_local_bytes", "cp_window_bytes", "grouped_mm_calls", "ep_calls"):
        assert short[name] == long[name]
    for name in ("hidden_grad_bytes", "ep_activation_bytes", "cp_compressed_bytes",
                 "cp_index_bytes", "mhc_work", "norm_work"):
        assert long[name] == 2 * short[name] > 0
