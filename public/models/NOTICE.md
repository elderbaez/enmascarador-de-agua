# Origen de los modelos

`agua-preciso.onnx` y `agua-rapido.onnx` son versiones modificadas de los modelos
DeepLabv3+ (Xception-65 y MobileNetV2) entrenados con ADE20K que publican los autores de
[TensorFlow Models](https://github.com/tensorflow/models/tree/master/research/deeplab),
bajo licencia Apache 2.0 (ver `LICENSE`).

Modificaciones: conversión a ONNX, entrada de tamaño variable, salida reducida a la
probabilidad de agua y pesos en 8 bits. El proceso completo está en
`scripts/convertir_modelo.py`.

Los modelos se entrenaron con imágenes de ADE20K, un conjunto de datos con sus propias
condiciones de uso: https://groups.csail.mit.edu/vision/datasets/ADE20K/
