# Origen del modelo

`agua-2.onnx` es un detector de agua hecho para esta aplicación. El proceso completo está
en `scripts/modelo/`.

## Obras de terceros que incluye o de las que deriva

- **TIPS ViT-S/14** (*Text-Image Pretraining with Spatial awareness*, Google DeepMind):
  codificador de partida, reentrenado aquí. https://github.com/google-deepmind/tips,
  licencia Apache 2.0 (ver `LICENSE`) y materiales bajo CC BY 4.0. Modificaciones: ajuste
  con las fotos de abajo, decodificador nuevo, conversión a ONNX y pesos en 8 bits.
- **TIPSv2 ViT-L/14** y su cabecera de segmentación para ADE20K, de los mismos autores y
  con la misma licencia: se usaron para etiquetar las fotos de entrenamiento. No se
  distribuyen con la aplicación.

## Fotos con las que se entrenó

No se distribuye ninguna, ni aquí ni en el repositorio.

- [LADI v2](https://registry.opendata.aws/ladi/) (MIT Lincoln Laboratory, CC BY 4.0).
- [NOAA Emergency Response Imagery](https://registry.opendata.aws/noaa-eri/) (NOAA, uso libre).
- [Open Images](https://storage.googleapis.com/openimages/web/index.html) (fotos CC BY 2.0 de sus autores en Flickr).
- Cuatro fotos de dron propias del proyecto, marcadas a mano.
