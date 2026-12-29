"""Execute the two pinned GNM v4 LiteRT FlatBuffers as static CUDA graphs.

This is a narrow adapter for the exact operators and shapes in the two
checkpoints. There is no model export or serialized engine to keep in sync.
Only the initial trace runs Python for individual layers. All later frames
copy inputs, replay GPU work and read a contiguous vector of predictions.
"""

import mmap
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from ai_edge_litert import schema_py_generated as schema


@dataclass
class Op:
    name: str
    inputs: list
    outputs: list
    options: object
    shape: tuple


def _shape(tensor):
    return tuple(map(int, tensor.ShapeAsNumpy())) if tensor.ShapeLength() else ()


def _read(data, key):
    model = schema.Model.GetRootAsModel(data, 0)
    sig = next(
        s
        for i in range(model.SignatureDefsLength())
        if (s := model.SignatureDefs(i)).SignatureKey().decode() == key
    )
    graph = model.Subgraphs(sig.SubgraphIndex())
    inputs = {
        sig.Inputs(i).Name().decode(): sig.Inputs(i).TensorIndex()
        for i in range(sig.InputsLength())
    }
    outputs = {
        sig.Outputs(i).Name().decode(): sig.Outputs(i).TensorIndex()
        for i in range(sig.OutputsLength())
    }
    names = {v: k for k, v in vars(schema.BuiltinOperator).items() if isinstance(v, int)}
    ops = []
    for i in range(graph.OperatorsLength()):
        item = schema.OperatorT.InitFromObj(graph.Operators(i))
        name = names[model.OperatorCodes(item.opcodeIndex).BuiltinCode()]
        ops.append(
            Op(
                name,
                item.inputs.tolist(),
                item.outputs.tolist(),
                item.builtinOptions,
                _shape(graph.Tensors(item.outputs[0])),
            )
        )

    # Decode shape/axis constants on the host. Keep dense weights in half
    # precision. Residuals, layer statistics and the camera math stay FP32.
    half_ops = {"FULLY_CONNECTED"}
    if key == "serving_default":
        half_ops.update(("CONV_2D", "DEPTHWISE_CONV_2D"))
    linear_weights = {i for op in ops if op.name in half_ops for i in op.inputs[1:] if i >= 0}
    constants = {-1: None}
    for i in range(graph.TensorsLength()):
        t = graph.Tensors(i)
        buf = model.Buffers(t.Buffer())
        if buf.Size():
            raw = np.frombuffer(data, np.uint8, buf.Size(), buf.Offset())
        elif buf.DataLength():
            raw = buf.DataAsNumpy()
        else:
            continue
        if t.Type() == schema.TensorType.INT32:
            constants[i] = tuple(raw.view(np.int32).tolist())
        elif t.Type() == schema.TensorType.FLOAT32:
            a = raw.view(np.float32).reshape(_shape(t))
            dtype = torch.float16 if i in linear_weights else torch.float32
            constants[i] = torch.from_numpy(a).to("cuda", dtype=dtype)
        else:
            raise ValueError(f"Unexpected constant type {t.Type()}")
    tensors = {}
    for name, idx in inputs.items():
        t = graph.Tensors(idx)
        dtype = torch.uint8 if t.Type() == schema.TensorType.UINT8 else torch.float32
        tensors[name] = torch.zeros(_shape(t), dtype=dtype, device="cuda")
        constants[idx] = tensors[name]
    ops = _fuse_transformer(ops, constants, key == "inference_with_camera_to_image")
    return tensors, constants, ops, outputs


def _fuse_transformer(ops, constants, gmr):
    """Recognize the pinned ViT's expanded layer norms and attention."""
    norm = [
        "MUL",
        "MEAN",
        "MEAN",
        "MUL",
        "SUB",
        "RESHAPE",
        "SUB",
        "ADD",
        "RESHAPE",
        "RSQRT",
        "MUL",
        "MUL",
        "ADD",
    ]
    attn = ["BATCH_MATMUL", "SOFTMAX", "TRANSPOSE", "BATCH_MATMUL"]
    projects = ["FULLY_CONNECTED", "RESHAPE"] * 3
    names = [op.name for op in ops]
    last_use = {t: j for j, op in enumerate(ops) for t in op.inputs}
    fused = []
    i = 0
    while i < len(ops):
        if names[i : i + len(norm)] == norm and all(
            last_use.get(t, -1) < i + len(norm)
            for node in ops[i : i + len(norm) - 1]
            for t in node.outputs
        ):
            block = ops[i : i + len(norm)]
            inputs = [block[0].inputs[0], block[10].inputs[1], block[-1].inputs[1]]
            eps = constants[block[7].inputs[1]].item()
            fused.append(Op("NORM", inputs, block[-1].outputs, eps, block[-1].shape))
            i += len(norm)
        elif gmr and names[i : i + 6] == projects:
            # Self-attention projects K,V,Q from the same input. Cross-attention
            # shares only K and V. Pack the weights once before graph capture.
            block = ops[i : i + 6]
            count = 3 if block[4].inputs[0] == block[0].inputs[0] else 2
            layers = block[: 2 * count : 2]
            assert all(op.inputs[0] == layers[0].inputs[0] for op in layers)
            inputs = [layers[0].inputs[0]]
            for param in (1, 2):
                ids = [op.inputs[param] for op in layers]
                assert min(ids) >= 0 and all(last_use[k] < i + 2 * count for k in ids)
                constants[ids[0]] = torch.cat([constants.pop(k) for k in ids])
                inputs.append(ids[0])
            outputs = [op.outputs[0] for op in block[1 : 2 * count : 2]]
            fused.append(Op("PACKED_PROJECTION", inputs, outputs, count, block[1].shape))
            i += count * 2
        elif gmr and names[i : i + 4] == attn:
            qk, softmax, v, product = ops[i : i + 4]
            assert product.inputs == v.outputs + softmax.outputs and product.options.adjY
            assert names[i + 4 : i + 7] == ["TRANSPOSE", "RESHAPE", "FULLY_CONNECTED"]
            fused.append(
                Op("ATTENTION", qk.inputs + v.inputs[:1], product.outputs, None, product.shape)
            )
            i += 4
        else:
            node = ops[i]
            # Leave projections in FP16. The next kernel either consumes
            # half inputs or promotes them when adding the FP32 residual.
            if (
                gmr
                and node.name == "FULLY_CONNECTED"
                and (
                    names[i + 1] == "GELU"
                    or (names[i + 1] == "ADD" and node.shape[-1] == 1024)
                    or (names[i + 1] == "RESHAPE" and ops[i + 1].shape[-2:] == (16, 64))
                )
            ):
                node.name = "PROJECTION"
            fused.append(node)
            i += 1
    return fused


_SIMPLE = {
    "ADD": torch.add,
    "SUB": torch.sub,
    "MUL": torch.mul,
    "DIV": torch.div,
    "SQUARE": torch.square,
    "ABS": torch.abs,
    "EXP": torch.exp,
    "LOG": torch.log,
    "RELU": torch.relu,
    "NEG": torch.neg,
    "RSQRT": torch.rsqrt,
    "SIGN": torch.sign,
    "SIN": torch.sin,
    "COS": torch.cos,
    "MAXIMUM": torch.maximum,
    "MINIMUM": torch.minimum,
    "LESS": torch.lt,
    "LESS_EQUAL": torch.le,
    "GREATER_EQUAL": torch.ge,
    "SELECT": torch.where,
}


def _evaluate(op, args):
    n, o, x = op.name, op.options, args[0]
    if n in _SIMPLE:
        y = _SIMPLE[n](*args)
    elif n == "CAST":
        y = x.float()
    elif n == "NORM":
        y = F.layer_norm(x, (x.shape[-1],), args[1].flatten(), args[2].flatten(), o)
    elif n == "PACKED_PROJECTION":
        packed = F.linear(x.half(), args[1], args[2])
        return tuple(part.view(op.shape) for part in packed.chunk(o, dim=-1))
    elif n == "ATTENTION":
        # The exported query already contains the scale. V is [B,T,H,D].
        y = F.scaled_dot_product_attention(
            x.half(), args[1].mT.half(), args[2].transpose(1, 2).half(), scale=1.0
        ).mT
    elif n in ("FULLY_CONNECTED", "PROJECTION"):
        w, b = args[1:]
        y = F.linear(x.reshape(-1, w.shape[1]).half(), w, b).view(op.shape)
        if n == "FULLY_CONNECTED":
            y = y.float()
    elif n == "RESHAPE":
        y = x.reshape(op.shape)
    elif n == "TRANSPOSE":
        y = x.permute(args[1])
    elif n == "BATCH_MATMUL":
        x = x.float()
        b = args[1]
        y = (x.mT if o.adjX else x) @ (b.mT if o.adjY else b)
    elif n == "GELU":
        y = F.gelu(x, approximate="tanh" if o.approximate else "none")
    elif n == "SOFTMAX":
        y = F.softmax(x, dim=-1)
    elif n == "MEAN":
        y = x.mean(args[1], keepdim=o.keepDims)
    elif n == "SPLIT":
        return args[1].chunk(o.numSplits, dim=x[0])
    elif n == "SLICE":
        y = x[tuple(slice(start, start + size) for start, size in zip(args[1], op.shape))]
    elif n == "PACK":
        y = torch.stack(args, dim=o.axis)
    elif n == "CONCATENATION":
        y = torch.cat(args, dim=o.axis)
    elif n in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        w, b = args[1:]
        depthwise = n == "DEPTHWISE_CONV_2D"
        groups = x.shape[3] if depthwise else 1
        w = w.permute(3, 0, 1, 2) if depthwise else w.permute(0, 3, 1, 2)
        x = x.permute(0, 3, 1, 2).to(w.dtype)
        pad = 0
        if o.padding == schema.Padding.SAME:
            # The strided 3x3 stages need a single bottom/right pixel.
            if o.strideH == 2:
                x = F.pad(x, (0, 1, 0, 1))
            else:
                pad = 1
        y = F.conv2d(x, w, b, stride=o.strideH, padding=pad, groups=groups)
        y = y.permute(0, 2, 3, 1)
    else:
        raise ValueError(f"Unsupported GNM operation {n}")
    if getattr(o, "fusedActivationFunction", 0) == schema.ActivationFunctionType.RELU:
        y = y.relu()
    return (y,)


def _trace(constants, ops, outputs):
    values = constants.copy()
    last = {i: j for j, op in enumerate(ops) for i in op.inputs if i not in constants}
    for j, op in enumerate(ops):
        results = _evaluate(op, [values[i] for i in op.inputs])
        values.update(zip(op.outputs, results, strict=True))
        for i in set(op.inputs):
            if last.get(i) == j and i not in outputs.values():
                del values[i]
    return torch.cat([values[i].flatten() for i in outputs.values()])


class CudaModel:
    backend = "CUDA"

    @torch.inference_mode()
    def __init__(self, path, signature):
        self.stream = torch.cuda.Stream(priority=-1)
        with torch.cuda.stream(self.stream):
            with (
                open(path, "rb") as file,
                mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as data,
            ):
                self.inputs, self.constants, ops, outputs = _read(data, signature)
            self.shapes = {
                k: next(op.shape for op in ops if i in op.outputs) for k, i in outputs.items()
            }
            for _ in range(2):
                _trace(self.constants, ops, outputs)
            self.stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.result = _trace(self.constants, ops, outputs)
            self.stream.synchronize()

    @torch.inference_mode()
    def __call__(self, **inputs):
        with torch.cuda.stream(self.stream):
            for name, target in self.inputs.items():
                target.copy_(torch.from_numpy(inputs[name]), non_blocking=True)
            self.graph.replay()
            data = self.result.cpu().numpy()
        result = {}
        offset = 0
        for name, shape in self.shapes.items():
            end = offset + int(np.prod(shape))
            result[name] = data[offset:end].reshape(shape)
            offset = end
        return result
