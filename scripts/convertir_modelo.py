"""Genera los modelos de public/models a partir de los originales de DeepLabv3+ (ADE20K).

No hace falta ejecutarlo para usar la aplicación: los modelos ya están en el repositorio.

  pip install tensorflow-cpu "numpy<2.4" tf2onnx onnx onnxruntime
  B=https://storage.googleapis.com/download.tensorflow.org/models
  curl -O $B/deeplabv3_xception_ade20k_train_2018_05_29.tar.gz   # preciso
  curl -O $B/deeplabv3_mnv2_ade20k_train_2018_12_03.tar.gz       # rápido
  # descomprimir y, con cada frozen_inference_graph.pb:
  python scripts/convertir_modelo.py RUTA/frozen_inference_graph.pb public/models/agua-preciso.onnx

Cambios respecto al original:
  - admite cualquier tamaño de entrada (lados de 8k+1 píxeles) en lugar de 513x513 fijo;
  - entrada `image`: [1, alto, ancho, 3] RGB en 0..255, sin normalizar;
  - salida `water`: probabilidad de agua, suma de las clases acuáticas de ADE20K;
  - pesos guardados en 8 bits por canal (4 veces más pequeño, sin pérdida apreciable).
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
import tf2onnx
from onnx import TensorProto, helper, numpy_helper

# Índices de ADE20K con 0 = fondo: water, sea, river, swimming pool, waterfall, lake
WATER = [22, 27, 61, 110, 114, 129]
INPUT, LOGITS = "sub_7", "logits/semantic/BiasAdd"


def load_graph(path):
    """Grafo de TensorFlow sin preproceso ni postproceso."""
    graph = tf.compat.v1.GraphDef()
    with open(path, "rb") as f:
        graph.ParseFromString(f.read())
    clean = tf.compat.v1.GraphDef()
    for n in graph.node:
        c = clean.node.add()
        if n.name == INPUT:
            c.name, c.op = INPUT, "Placeholder"
            c.attr["dtype"].type = tf.float32.as_datatype_enum
            c.attr["shape"].shape.CopyFrom(tf.TensorShape([1, 513, 513, 3]).as_proto())
        else:
            c.CopyFrom(n)
            data_inputs = [i for i in c.input if not i.startswith("^")]
            del c.input[:]
            c.input.extend(data_inputs)
    return tf.compat.v1.graph_util.extract_sub_graph(clean, [LOGITS])


def make_dynamic(g):
    """Sustituye las operaciones atadas a 513x513 por otras que dependen de la entrada."""
    del g.value_info[:]
    const = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    scale = {n.output[0]: const[n.input[2]][2] for n in g.node if n.op_type == "Resize"}
    resizes = [n for n in g.node if n.op_type == "Resize"]
    same = next(n for n in resizes if np.isclose(scale[n.output[0]], 1))
    pool = next(n for n in resizes if scale[n.output[0]] > 10)
    up = next(n for n in resizes if n is not same and n is not pool)
    concat = next(n for n in g.node if pool.output[0] in n.input)
    beside_pool = next(i for i in concat.input if i != pool.output[0])

    node = helper.make_node
    nodes = []
    for n in g.node:
        if n.op_type == "AveragePool":
            nodes.append(node("GlobalAveragePool", [n.input[0]], [n.output[0]]))
        elif n is same:
            nodes.append(node("Identity", [n.input[0]], [n.output[0]]))
        elif n is pool:
            nodes += [
                node("Shape", [beside_pool], ["pool_hw"], start=2, end=4),
                node("Concat", ["one_one", "pool_hw"], ["pool_size"], axis=0),
                node("Expand", [n.input[0], "pool_size"], [n.output[0]]),
            ]
        elif n is up:
            nodes += [
                node("Shape", [same.input[0]], ["up_hw"], start=2, end=4),
                node("Shape", [n.input[0]], ["up_nc"], start=0, end=2),
                node("Concat", ["up_nc", "up_hw"], ["up_size"], axis=0),
                node("Resize", [n.input[0], "", "", "up_size"], [n.output[0]],
                     mode="linear", coordinate_transformation_mode="align_corners"),
            ]
        else:
            nodes.append(n)
    g.initializer.append(numpy_helper.from_array(np.array([1, 1], np.int64), "one_one"))
    return nodes


def add_io(g, nodes):
    """Normalización a la entrada y probabilidad de agua a la salida."""
    node = helper.make_node
    first, last = g.input[0].name, g.output[0].name
    for name, value in [("k_scale", np.float32(1 / 127.5)), ("k_one", np.float32(1)),
                        ("k_cls", np.array(WATER, np.int64)), ("k_ax", np.array([3], np.int64))]:
        g.initializer.append(numpy_helper.from_array(np.array(value), name))
    del g.input[:], g.output[:]
    g.input.append(helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, "h", "w", 3]))
    g.output.append(helper.make_tensor_value_info("water", TensorProto.FLOAT, [1, "oh", "ow"]))
    return [
        node("Mul", ["image", "k_scale"], ["image_scaled"]),
        node("Sub", ["image_scaled", "k_one"], [first]),
        *nodes,
        node("Softmax", [last], ["prob"], axis=3),
        node("Gather", ["prob", "k_cls"], ["water_prob"], axis=3),
        node("ReduceSum", ["water_prob", "k_ax"], ["water"], keepdims=0),
    ]


def quantize(g, nodes):
    """Pesos de las convoluciones en int8 por canal; el cálculo sigue siendo en coma flotante."""
    used = {i for n in nodes for i in n.input}
    keep, expand = [], []
    for t in g.initializer:
        if t.name not in used:
            continue
        a = numpy_helper.to_array(t)
        if a.dtype != np.float32 or a.ndim != 4 or a.size <= 2048:
            keep.append(t)
            continue
        s = np.abs(a).reshape(a.shape[0], -1).max(1) / 127
        s[s == 0] = 1e-8
        q = np.clip(np.round(a / s[:, None, None, None]), -127, 127).astype(np.int8)
        parts = [(q, "_q"), (s.astype(np.float32), "_s"), (np.zeros(len(s), np.int8), "_z")]
        keep += [numpy_helper.from_array(v, t.name + suffix) for v, suffix in parts]
        expand.append(helper.make_node("DequantizeLinear", [t.name + x for _, x in parts], [t.name], axis=0))
    del g.initializer[:]
    g.initializer.extend(keep)
    return expand + nodes


def sort_nodes(g, nodes):
    have = {i.name for i in g.initializer} | {i.name for i in g.input} | {""}
    ordered, pending = [], nodes
    while pending:
        ready = [n for n in pending if all(i in have for i in n.input)]
        assert ready, "grafo con ciclos o entradas sin definir"
        ordered += ready
        have |= {o for n in ready for o in n.output}
        ids = {id(n) for n in ready}
        pending = [n for n in pending if id(n) not in ids]
    del g.node[:]
    g.node.extend(ordered)


def main(src, dst):
    tf_graph = load_graph(src)
    model, _ = tf2onnx.convert.from_graph_def(
        tf_graph, input_names=[INPUT + ":0"], output_names=[LOGITS + ":0"], opset=17)
    g = model.graph
    nodes = quantize(g, add_io(g, make_dynamic(g)))
    sort_nodes(g, nodes)
    model.doc_string = ""
    onnx.checker.check_model(model)
    onnx.save(model, dst)

    # Comparación con el original de TensorFlow
    x = np.random.default_rng(0).uniform(0, 255, (1, 513, 513, 3)).astype(np.float32)
    session = ort.InferenceSession(dst)
    ours = session.run(None, {"image": x})[0]
    with tf.Graph().as_default() as graph:
        tf.import_graph_def(tf_graph, name="")
        with tf.compat.v1.Session(graph=graph) as s:
            logits = s.run(LOGITS + ":0", {INPUT + ":0": x / 127.5 - 1})
    ref = tf.nn.softmax(logits).numpy()[..., WATER].sum(-1)
    print("diferencia media de probabilidad:", float(np.abs(ours - ref).mean()))
    print("con entrada 385x513:", session.run(None, {"image": x[:, :385]})[0].shape)


if __name__ == "__main__":
    main(*sys.argv[1:])
