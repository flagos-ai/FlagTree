# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Device fixtures for expert stages, independent of a checkpoint or model."""

from math import prod

from flagtree.flagmega import ir as fm
from flagtree.flagmega.artifacts import write_artifact
from flagtree.flagmega.compiler import Compiler
from flagtree.flagmega.evaluator import CheckpointWeightResolver, DictWeightResolver, TorchEvaluator
from flagtree.flagmega.runtime import load
from python.test.flagmega.sparse_experts.helpers import operand_types


def stage_module(definition, *, dtype="bfloat16", packed=False, distribution=None, hidden=72, intermediate=40, tokens=4,
                 weight_dtype=None, block_scaled=False, weight_block=16, **attrs):
    """Build one expert stage.

    ``block_scaled`` gives the projection scales rank 3, one entry per
    ``weight_block`` weight tile, which is how a native FP8 checkpoint ships
    them. Pair it with ``weight_dtype="float8_e4m3fn"`` to reproduce the
    quantized serving configuration; the two are independent so a test can
    isolate either the rank-3 scale indexing or the narrow weight dtype.
    """

    types = operand_types(dtype=dtype, tokens=tokens, hidden=hidden, intermediate=intermediate, routes=3, experts=5)
    if weight_dtype is not None:
        for name in ("gate_weight", "up_weight", "down_weight"):
            if name in types:
                types[name] = fm.tensor_type(weight_dtype, types[name].shape)
    if block_scaled:
        attrs.setdefault("weight_block_n", weight_block)
        attrs.setdefault("weight_block_k", weight_block)
        for name, weight in (("gate", "gate_weight"), ("up", "up_weight"), ("down", "down_weight")):
            scale = f"{name}_proj_scale"
            if scale not in types or weight not in types:
                continue
            experts, rows, columns = (dim.fixed_value for dim in types[weight].shape)
            types[scale] = fm.tensor_type("float32", (experts, -(-rows // weight_block), -(-columns // weight_block)))
    activation = definition.input_parameters[0].name
    if packed:
        tensor = types[activation]
        types[activation] = fm.tensor_type(fm.vector_type(dtype, (2, 2)), (*tensor.shape[:-1], tensor.shape[-1] // 4))
        if definition.op_name != "nn.sparse_experts_down":
            attrs["output_dtype"] = fm.vector_type(dtype, (2, 2))
    metadata = {}
    if distribution is not None:
        placement = fm.Placement((2, 2), "yx", "bb")
        metadata = {"auto_distribution": {"placement": placement.to_data()}}
        broadcast = fm.SBP.broadcast()
        token = fm.SBP.split_block_cyclic((0, ), 1) if distribution == "token_output" else broadcast
        feature_axis = 1 if distribution == "token_output" else 0
        feature = fm.SBP.split_block_cyclic((feature_axis, ), 2 if packed else 4)
        scalar_feature = fm.scale_split_units(feature, 4, 1) if packed else feature
        is_down = definition.op_name == "nn.sparse_experts_down"
        intermediate_policy = feature if distribution == "split_k" or not is_down else broadcast
        scalar_intermediate = (fm.scale_split_units(intermediate_policy, 4, 1)
                               if packed and intermediate_policy != broadcast else intermediate_policy)
        output_policy = broadcast if distribution == "split_k" else scalar_feature
        policies = {
            "q": (token, broadcast),
            "dispatched": (token, broadcast, broadcast),
            "activations": (token, broadcast, intermediate_policy),
            "router_expert_ids": (token, broadcast),
            "router_expert_weights": (token, broadcast),
            "gate_weight": (broadcast, scalar_intermediate, broadcast),
            "up_weight": (broadcast, scalar_intermediate, broadcast),
            "down_weight": (broadcast, output_policy, scalar_intermediate),
        }
        types = {
            parameter.name:
            fm.DistributedType(types[parameter.name], policies.get(parameter.name, (broadcast, broadcast)), placement)
            for parameter in definition.input_parameters
        }

    class Graph(fm.Module):

        def forward(self):
            inputs = tuple(
                self.input(parameter.name, types[parameter.name], id=parameter.name)
                for parameter in definition.input_parameters)
            result = definition.construct(*inputs, **attrs, name="expert_stage")
            if distribution is not None:
                result = fm.F.distributed.boxing(result, result.type.tensor)
            self.function("main", inputs, (result, ))

    return Graph(dialect="nn", stage="frozen_constants", entry="main", metadata=metadata).build()


def execute_and_reference(module, tmp_path, torch, *, checkpoint=None, overrides=None):
    compiled = Compiler().compile(module).module
    artifact = write_artifact(compiled, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True,
                              checkpoint=checkpoint)
    runtime = load(artifact, device="cuda:0")
    generator = torch.Generator().manual_seed(1793)
    values = {}
    for node_id in module.function_map[module.entry].parameters:
        node = module.node_map[node_id]
        tensor = fm.logical_type(node.type)
        shape = tuple(dim.fixed_value for dim in tensor.shape)
        if node_id == "router_expert_ids":
            value = (torch.arange(prod(shape)).reshape(shape) * 3 + 1).remainder(5).int()
        elif node_id.endswith("_scale"):
            # Powers of two keep the reference exact. A block scale is rank 3,
            # so the ramp runs over the flattened extent, not just the experts.
            value = (2.**(torch.arange(prod(shape)).remainder(3) - 1).float()).reshape(shape)
            if node_id.endswith("proj_scale"):
                value = value.flip(0).contiguous()
        elif node_id == "router_expert_weights":
            value = (torch.arange(prod(shape)).reshape(shape).remainder(3) + 1).float() / 8
        else:
            lanes = tensor.dtype.lanes if isinstance(tensor.dtype, fm.VectorType) else ()
            dtype = tensor.dtype.elem_type if lanes else tensor.dtype
            # Sixteenths are exact in FP8 E4M3 as well as in bf16/FP32, so the
            # same fixture serves a quantized weight without a rounding budget.
            value = (torch.randint(-16, 17,
                                   (*shape, *lanes), generator=generator).float() / 16).to(getattr(torch, dtype.value))
        values[node_id] = value
    values.update(overrides or {})
    resolver = CheckpointWeightResolver(checkpoint) if checkpoint is not None else DictWeightResolver({})
    expected = TorchEvaluator(resolver).run(module, values)[0]
    arguments = tuple(values[node_id].cuda() for node_id in module.function_map[module.entry].parameters)
    runtime.prepare(*arguments)
    output = runtime.run(*arguments)
    torch.cuda.synchronize()
    return output.cpu(), expected, runtime
