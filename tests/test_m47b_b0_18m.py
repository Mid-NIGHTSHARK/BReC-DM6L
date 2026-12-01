"""Pre-flight verification tests for Milestone 47B (1:1 Iso-Param B0-Standard-18M Dense Control)."""
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, summarize_optimizer_partition
from brec.eval_v2 import StaticDenseB0Engine
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.pareto_m12 import DenseB0MuonRef
from scripts.run_m47b_b0_18m_500m import make_b0_18m_config


def test_1_b0_18m_iso_param_budget_and_zero_emb_leak():
    cfg = make_b0_18m_config(vocab_size=8192, seq_len=4096)
    model = DenseB0MuonRef(cfg)
    assert_no_zero_dim_params(model)
    part = summarize_optimizer_partition(model.trainable_parameters(), cfg.vocab_size)
    _, _, is_nm, _ = build_v2_multi_optimizer(cfg.vocab_size, 1.8e-3, 1.1e-3, 10, 2)
    leaks = [k for k, v in tree_flatten(model.trainable_parameters()) if is_nm(k, v) and ("emb" in k.lower() or max(v.shape) >= cfg.vocab_size)]
    eng = StaticDenseB0Engine(model, global_cap=2048)
    kv_8k = eng.live_kv_fp16_kb(1808)
    print(
        f"\n  [B0-Standard-18M] d_ffn={cfg.d_ffn} | total={part['total']/1e6:.2f}M (vs 18.65M DM6L) | "
        f"NM={part['normuon']/1e6:.2f}M | awd={part['adam_wd']/1e6:.2f}M | nowd={part['adam_nowd']} | 8K_KV={kv_8k:.0f} KB"
    )
    assert not leaks, f"Embedding leaked into NorMuon: {leaks}"
    assert 18.45e6 <= part["total"] <= 18.90e6, f"Not 1:1 iso-param with 18.65M: {part['total']}"
    assert "core_norm.weight" in part["nowd_keys"]
    assert "layers.0.norm1.weight" in part["nowd_keys"]


def test_2_b0_18m_static_engine_parity_at_8l_d512():
    mx.random.seed(91)
    cfg = make_b0_18m_config(vocab_size=512, seq_len=128, target_params=10_000_000)
    cfg.d_ffn = 256
    model = DenseB0MuonRef(cfg)
    mx.eval(model.parameters())
    eng = StaticDenseB0Engine(model, global_cap=64)
    ids = mx.random.randint(0, 512, (1, 24), dtype=mx.int32)
    full = model(ids)
    lp, st = eng.prefill(ids[:, :10])
    md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, 9, :])).item())
    for t in range(10, 24):
        lt = eng.decode_one(int(ids[0, t].item()), st)
        md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
    print(f"\n  [B0-Standard-18M StaticDenseB0Engine parity] max_diff={md:.2e}")
    assert md < 1e-4


def test_3_b0_18m_full_scale_amp_v2_ram_and_step():
    mx.random.seed(93)
    mx.clear_cache()
    mx.reset_peak_memory()
    cfg = make_b0_18m_config(vocab_size=8192, seq_len=4096)
    model = DenseB0MuonRef(cfg)
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    lens_mx = mx.ones((8192,), dtype=mx.int32) * 3
    opt, _, _, _ = build_v2_multi_optimizer(cfg.vocab_size, 1.8e-3, 1.1e-3, 10, 2)
    opt.init(master)
    mx.eval(opt.state)

    vg = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True)[:2])
    def _micro(x):
        (loss, bpb), g = vg(model, x)
        return loss, bpb, g
    def _apply(mp, g):
        g, _ = optim.clip_grad_norm(g, 1.0)
        nm = opt.apply_gradients(g, mp)
        model.update(to_bf16(nm))
        return nm
    c_grad = mx.compile(_micro, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(_apply, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    x = mx.random.randint(0, 8192, (8, 736), dtype=mx.int32)
    bpbs = []
    for _ in range(3):
        loss, bpb, g = c_grad(x)
        mx.eval(loss, bpb, g)
        master = c_apply(master, to_fp32(g))
        mx.eval(master, model.state, opt.state)
        bpbs.append(round(float(bpb.item()), 3))
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    print(f"\n  [Full 18.6M B0-Standard AMP v2 B=8 L=736] Peak RAM={peak_gb:.2f} GB | BPBs={bpbs}")
    assert peak_gb < 5.0, f"B0-18M Peak RAM too high: {peak_gb:.2f} GB"
    assert bpbs[-1] < bpbs[0], f"B0-18M failed to decrease loss: {bpbs}"
