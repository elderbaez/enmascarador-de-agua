"""Convierte los pesos entrenados al ONNX que usa la aplicación.

    python exportar.py pesos.pt ../../public/models/agua-2.onnx

Entrada `image`: 1 × 504 × 504 × 3, RGB de 0 a 255. Salida `water`: 1 × 252 × 252,
logits (positivo = agua). Los pesos se guardan en 8 bits con un DequantizeLinear por
tensor, que ONNX Runtime resuelve una sola vez al cargar: el archivo ocupa la cuarta
parte y el cálculo sigue haciéndose en coma flotante.

Con la gráfica, la aplicación no usa el grafo: lee los pesos por su nombre y los calcula
con sus propios programas (src/engine-gpu.ts). Los metadatos llevan la respuesta a una
imagen de prueba, para que compruebe que la gráfica da el resultado correcto.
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


def rename_weights(graph):
    """Nombres de PyTorch para todos los pesos: torch.onnx.export los pierde en las capas lineales."""
    layers = (f'vit.blocks.{b}.{layer}.weight' for b in range(12) for layer in ('qkv', 'proj', 'fc1', 'fc2'))
    weights = {t.name for t in graph.initializer}
    names = {n.input[1]: next(layers) for n in graph.node if n.op_type == 'MatMul' and n.input[1] in weights}
    assert next(layers, None) is None, 'faltan capas lineales'
    for t in graph.initializer:
        if t.name.startswith('onnx::Expand'):
            names[t.name] = 'vit.start'
        names.setdefault(t.name, t.name.removeprefix('model.').replace('fixed', 'vit.positions'))
        t.name = names[t.name]
    for n in graph.node:
        for i, name in enumerate(n.input):
            n.input[i] = names.get(name, name)


def test_image():
    """Agua oscura con olas suaves a la izquierda y tierra con «tejados» a la derecha.

    src/engine-gpu.ts la genera igual."""
    y, x = np.mgrid[0:SIDE, 0:SIDE].astype(np.float64)
    wave = 6 * np.sin(x / 9 + y / 23)
    roof = (np.floor(x / 42) + np.floor(y / 36)) % 2 * 110
    grain = (x * 7 + y * 13) % 29
    water = np.stack([44 + wave, 58 + wave, 62 + wave], -1)
    land = np.stack([96 + roof + grain, 84 + roof * 0.6 + grain, 60 + roof * 0.5 + grain], -1)
    return np.where((x < 230 + 30 * np.sin(y / 50))[..., None], water, land).astype(np.float32)[None]


def quantize_weights(source, target, min_size=4096):
    """Pesos en int8 por canal, con vuelta a coma flotante dentro del propio modelo."""
    model = onnx.load(source)
    graph = model.graph
    rename_weights(graph)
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
    image = test_image()
    with tempfile.TemporaryDirectory() as folder:
        full = os.path.join(folder, 'agua.onnx')
        torch.onnx.export(wrapped, (torch.from_numpy(image),), full, input_names=['image'], output_names=['water'],
                          opset_version=17, dynamo=False)
        quantize_weights(full, target)
    options = onnxruntime.SessionOptions()
    options.add_session_config_entry('session.disable_quant_qdq', '1')  # como en la aplicación: sin atajos en 8 bits
    session = onnxruntime.InferenceSession(target, options, providers=['CPUExecutionProvider'])
    got = session.run(None, {'image': image})[0]
    with torch.no_grad():
        expected = wrapped(torch.from_numpy(image)).numpy()
    # Una muestra de la respuesta, en una rejilla de 16 × 16, para que la aplicación compruebe la gráfica.
    done = onnx.load(target)
    helper.set_model_props(done, {'prueba': ' '.join(f'{v:.3f}' for v in got[0, 7::16, 7::16].ravel())})
    onnx.save(done, target)
    print(f'{target}: {os.path.getsize(target) / 1e6:.1f} MB; en la imagen de prueba, {100 * (got > 0).mean():.0f} % de agua '
          f'y diferencia media con PyTorch de {np.abs(got - expected).mean():.3f} en logits')


if __name__ == '__main__':
    main(*sys.argv[1:3])
