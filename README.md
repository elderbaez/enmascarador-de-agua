# Enmascarador de agua

Aplicación web que detecta el agua en tus fotos y genera las máscaras que necesita tu
programa de fotogrametría para ignorarla. Los reflejos y las olas cambian de una foto a
otra, y eso produce puntos de enlace falsos, ruido y agujeros en el modelo.

Todo se procesa en el navegador: las fotos no se suben a ningún servidor.

## Uso

1. **Añade las fotos** o la carpeta entera del vuelo (JPG, PNG o WebP).
2. **Detecta el agua.** Un modelo de segmentación analiza todo el lote.
3. **Revisa las miniaturas** y corrige lo que haga falta con la varita, el pincel o el
   polígono. Sensibilidad, margen y limpieza de manchas se aplican a todas las fotos, y
   cambiarlos no borra los retoques.
4. **Exporta** eligiendo tu programa, a un ZIP o directamente a una carpeta (Chrome y Edge).

| Programa | Máscara de `DJI_0001.JPG` | Cómo se usa |
| --- | --- | --- |
| Agisoft Metashape | `DJI_0001_mask.png` | Importar máscaras desde archivo, plantilla `{filename}_mask.png` |
| RealityScan / RealityCapture | `DJI_0001.JPG.mask.png` | En la misma carpeta que las fotos, importándolo todo a la vez |
| WebODM / OpenDroneMap | `DJI_0001_mask.png` | Subirlas junto con las fotos |
| COLMAP | `DJI_0001.JPG.png` | `--ImageReader.mask_path` |
| Otro | plantilla propia | Con opción de invertir los colores |

Las máscaras son PNG de 8 bits en gris, solo con valores 0 (agua, ignorar) y 255 (usar), y
con las mismas dimensiones que la foto. Si la foto lleva rotación EXIF, la máscara sigue la
orientación de los píxeles guardados, no la que muestra el visor.

También se pueden exportar las **fotos con el agua en negro**, para programas que no admiten
máscaras. Conservan EXIF, GPS y XMP, pero se recomprimen y el borde negro puede generar
puntos falsos: si tu programa admite máscaras, usa máscaras.

## Limitaciones

- La detección no es perfecta. Lo que peor lleva: marismas y zonas intermareales, agua muy
  turbia, reflejos nítidos y nieve. Revisa siempre el lote antes de exportar.
- Los navegadores no abren TIFF ni RAW/DNG: conviértelos antes a JPG.
- El trabajo no se guarda entre sesiones. Exporta antes de cerrar la pestaña.
- Con WebGPU (Chrome, Edge y Safari recientes) la detección usa la gráfica. Sin ella va por
  CPU, a unos segundos por foto.

## Desarrollo

```sh
npm install
npm run dev      # servidor local
npm test         # pruebas
npm run build    # versión de producción en dist/
```

`dist/` es un sitio estático que funciona en cualquier alojamiento con HTTPS. Para publicarlo
en GitHub Pages: *Settings › Pages › Source: GitHub Actions*. A partir de ahí se publica solo
con cada cambio en `main`.

- `src/core/`: máscara, refinado de bordes, varita, PNG, metadatos JPEG y nombres. Sin interfaz.
- `src/detect.worker.ts`: ejecución del modelo con ONNX Runtime Web.
- `src/media.worker.ts`: miniaturas y exportación.
- `src/ui/`: editor, lista y diálogo de exportación.
- `scripts/convertir_modelo.py`: cómo se obtuvieron los modelos de `public/models/`, que
  tienen su [propia licencia](public/models/NOTICE.md).
