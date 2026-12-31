"""Convierte los pesos entrenados al ONNX que usa la aplicación.

    python exportar.py pesos.pt ../../public/models/agua-2.onnx

Entrada `image`: 1 × 504 × 504 × 3, RGB de 0 a 255. Salida `water`: 1 × 252 × 252,
logits (positivo = agua). Los pesos se guardan en 8 bits con un DequantizeLinear por
tensor, que ONNX Runtime resuelve una sola vez al cargar: el archivo ocupa la cuarta
parte y el cálculo sigue haciéndose en coma flotante.
"""
import os
import sys
import tempfile
from collections import defaultdict

import numpy as np
import onnx
import onnxruntime
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import helper, numpy_helper

from red import PATCH, Agua

SIDE = 504


class Exportable(nn.Module):
    """La red con la incrustación de posición ya calculada para el tamaño fijo de entrada."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        n = SIDE // PATCH
        self.register_buffer('fixed', model.vit.positions(n, n).detach().clone())
        model.vit.positions = lambda h, w: self.fixed

    def forward(self, image):
        return self.model(image.permute(0, 3, 1, 2) / 255.0)[:, 0]


def fuse_batchnorm(model):
    for m in model.modules():
        if isinstance(m, nn.Sequential) and len(m) >= 2 and isinstance(m[0], nn.Conv2d) and isinstance(m[1], nn.BatchNorm2d):
            m[0] = nn.utils.fusion.fuse_conv_bn_eval(m[0], m[1])
            m[1] = nn.Identity()


def quantize_weights(source, target, min_size=4096):
    """Pesos en int8 por canal, con vuelta a coma flotante dentro del propio modelo."""
    model = onnx.load(source)
    graph = model.graph
    users = defaultdict(list)
    for node in graph.node:
        for name in node.input:
            users[name].append(node)
    kept, packed, unpack = [], [], []
    for tensor in graph.initializer:
        value = numpy_helper.to_array(tensor)
        nodes = users[tensor.name]
        weights = nodes and all(n.op_type in ('Conv', 'MatMul', 'Gemm') for n in nodes)
        if value.dtype != np.float32 or value.size < min_size or not weights:
            kept.append(tensor)
            continue
        transposed = nodes[0].op_type == 'Gemm' and any(a.name == 'transB' and a.i for a in nodes[0].attribute)
        axis = 0 if nodes[0].op_type == 'Conv' or transposed else value.ndim - 1
        others = tuple(i for i in range(value.ndim) if i != axis)
        scale = np.maximum(np.abs(value).max(others), 1e-12) / 127
        shape = [-1 if i == axis else 1 for i in range(value.ndim)]
        q = np.clip(np.round(value / scale.reshape(shape)), -127, 127).astype(np.int8)
        names = [f'{tensor.name}_{s}' for s in ('q', 'escala', 'cero')]
        for name, data in zip(names, (q, scale.astype(np.float32), np.zeros(scale.shape, np.int8))):
            packed.append(numpy_helper.from_array(data, name))
        unpack.append(helper.make_node('DequantizeLinear', names, [tensor.name], axis=axis, name=f'expandir_{tensor.name}'))
    nodes = list(graph.node)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(kept + packed)
    graph.node.extend(unpack + nodes)
    onnx.checker.check_model(model)
    onnx.save(model, target)


def main(weights, target):
    model = Agua()
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.eval()
    fuse_batchnorm(model)
    wrapped = Exportable(model).eval()
    # Manchas de color suaves: con ruido puro la red daría respuestas que no se ven en una foto.
    spots = F.interpolate(torch.rand(1, 3, 12, 12), size=(SIDE, SIDE), mode='bicubic').clamp(0, 1)
    image = spots.permute(0, 2, 3, 1).contiguous() * 255
    with tempfile.TemporaryDirectory() as folder:
        full = os.path.join(folder, 'agua.onnx')
        torch.onnx.export(wrapped, (image,), full, input_names=['image'], output_names=['water'],
                          opset_version=17, dynamo=False)
        quantize_weights(full, target)
    with torch.no_grad():
        expected = wrapped(image).numpy()
    session = onnxruntime.InferenceSession(target, providers=['CPUExecutionProvider'])
    got = session.run(None, {'image': image.numpy()})[0]
    # En logits: por debajo de 1 no cambia la máscara más que en algún píxel del borde.
    print(f'{target}: {os.path.getsize(target) / 1e6:.1f} MB, diferencia media {np.abs(got - expected).mean():.2f} en logits')


if __name__ == '__main__':
    main(*sys.argv[1:3])
