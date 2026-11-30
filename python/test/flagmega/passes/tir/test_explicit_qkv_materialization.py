# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""QKV and normalization collectives must remain outside RoPE."""

from flagtree.flagmega import ir as fm
from flagtree.flagmega.ir.ops.nn._paged_attention_state import (
    PagedAttentionStateConfig, )
from flagtree.flagmega.passes.tir.fuse_distributed_ops import fuse_distributed_ops


def _distributed(value_type, policies, placement, partial=None):
    return fm.DistributedType(value_type, policies, placement, partial)


def _graph(*, extra_q_user=False, reduce_op=fm.ReduceOp.SUM, rotary_dim=None):
    placement = fm.Placement((2, 4), "yx", "bb")
    broadcast = fm.SBP.broadcast()
    output_split = fm.SBP.split_block_cyclic((1, ), 1)
    partial = fm.SBP.partial((0, ), reduce_op)
    vector = fm.VectorType(fm.DType.BFLOAT16, (2, ))
    q_packed_tensor = fm.tensor_type(vector, (1, 4))
    kv_packed_tensor = fm.tensor_type(vector, (1, 2))
    partial_qkv = fm.TupleType((
        _distributed(q_packed_tensor, (broadcast, output_split), placement, partial),
        _distributed(kv_packed_tensor, (broadcast, output_split), placement, partial),
        _distributed(kv_packed_tensor, (broadcast, output_split), placement, partial),
    ))
    materialized_qkv = fm.TupleType(
        tuple(_distributed(field.tensor, field.axis_policies, placement) for field in partial_qkv.fields))
    q_logical = _distributed(
        fm.tensor_type(vector, (1, 2, 2)),
        (broadcast, broadcast, broadcast),
        placement,
    )
    kv_logical = _distributed(
        fm.tensor_type(vector, (1, 1, 2)),
        (broadcast, broadcast, broadcast),
        placement,
    )
    parameter = _distributed(fm.tensor_type(vector, (2, )), (broadcast, ), placement)
    trig = _distributed(
        (fm.tensor_type("float32", (1, 1, rotary_dim)) if rotary_dim is not None else fm.tensor_type(
            fm.VectorType(fm.DType.FLOAT32, (2, 2)), (1, 1, 1))),
        (broadcast, broadcast, broadcast),
        placement,
    )
    state_type = PagedAttentionStateConfig(1, 1, 4, block_size=4, num_blocks=1, lanes=2).ref_type

    class Graph(fm.Module):

        def __init__(self):
            super().__init__(dialect="ftt", stage="frozen_constants", entry="main")

        def forward(self):
            source = self.input("partial_qkv", partial_qkv, id="partial_qkv")
            q_scale = self.input("q_scale", parameter, id="q_scale")
            k_scale = self.input("k_scale", parameter, id="k_scale")
            bias = self.input("bias", parameter, id="bias")
            cos = self.input("cos", trig, id="cos")
            sin = self.input("sin", trig, id="sin")
            state = self.input("state", state_type, id="state")
            q_stats = self.input("q_stats",
                                 _distributed(
                                     fm.tensor_type("float32", (1, 1, 2, 1)),
                                     (broadcast, ) * 4,
                                     placement,
                                 ))
            k_stats = self.input("k_stats",
                                 _distributed(
                                     fm.tensor_type("float32", (1, 1, 1, 1)),
                                     (broadcast, ) * 4,
                                     placement,
                                 ))
            layer = fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), 0, name="layer")
            advance = fm.F.builtin.scalar_const(fm.tensor_type("bool", ()), True, name="advance")
            combined = fm.F.distributed.boxing(source, materialized_qkv, name="combined")
            packed = fm.F.tensors.get_items(combined, 0, 1, 2, name_prefix="packed")
            broadcast_packed = tuple(
                fm.F.distributed.sharded_view(
                    value,
                    _distributed(
                        materialized_qkv.fields[index].tensor,
                        (broadcast, broadcast),
                        placement,
                    ),
                    name=f"broadcast_{index}",
                ) for index, value in enumerate(packed))
            views = tuple(
                fm.F.tensors.reshape(
                    value,
                    tuple(dimension.fixed_value for dimension in logical.tensor.shape),
                    name=f"view_{index}",
                ) for index, (value, logical) in enumerate(zip(broadcast_packed, (q_logical, kv_logical, kv_logical))))
            qkv = fm.F.builtin.tuple(*views, name="qkv")
            fused_input = fm.F.nn.qkv_rope_with_cache(
                qkv,
                q_scale,
                k_scale,
                bias,
                bias,
                cos,
                sin,
                state,
                layer,
                advance,
                q_stats,
                k_stats,
                q_axis=-1,
                q_epsilon=1e-6,
                q_use_mean=False,
                k_axis=-1,
                k_epsilon=1e-6,
                k_use_mean=False,
                rotary_dim=rotary_dim,
                qkv_layout=("seq", "head", "dim"),
                attention_layout=("seq", "head", "dim"),
                name="qkv_rope",
            )
            outputs = [fused_input]
            if extra_q_user:
                outputs.append(views[0])
            self.function(
                "main",
                (source, q_scale, k_scale, bias, cos, sin, state, q_stats, k_stats),
                tuple(outputs),
            )

    return Graph().build()


def test_keeps_single_use_partial_materialization_outside_rope():
    module = fuse_distributed_ops(_graph())

    fused = module.node_map["qkv_rope"]
    assert fused.op == "nn.qkv_rope_with_cache"
    assert len(fused.inputs) == 12
    assert module.node_map["combined"].op == "distributed.boxing"


def test_keeps_collective_when_a_q_view_has_an_additional_user():
    module = fuse_distributed_ops(_graph(extra_q_user=True))

    assert module.node_map["qkv_rope"].op == "nn.qkv_rope_with_cache"
    assert module.node_map["combined"].op == "distributed.boxing"


def test_keeps_non_sum_partial_collective():
    module = fuse_distributed_ops(_graph(reduce_op=fm.ReduceOp.MAX))

    assert module.node_map["qkv_rope"].op == "nn.qkv_rope_with_cache"
    assert module.node_map["combined"].op == "distributed.boxing"
