# Enmascarador de agua

Aplicación web que detecta el agua en tus fotos y genera las máscaras que necesita tu
programa de fotogrametría para ignorarla. Los reflejos y las olas cambian de una foto a
otra, y eso produce puntos de enlace falsos, ruido y agujeros en el modelo.

Todo se procesa en el navegador: las fotos no se suben a ningún servidor.

## Uso

1. **Añade las fotos** o la carpeta entera del vuelo (JPG, PNG o WebP). La detección empieza
   sola.
2. **Déjalo trabajando.** Va foto a foto, dice cuánto falta y mantiene la pantalla encendida.
   Deja la página a la vista: los navegadores pausan las que quedan detrás.
3. **Descarga las máscaras** eligiendo tu programa, en un ZIP o directamente a una carpeta
   (Chrome y Edge).

Si se cierra la página a medias, vuelve a añadir las mismas fotos: las que ya estaban
analizadas se recuperan al momento. Las fotos con zonas en las que el modelo no se decide
quedan señaladas como «dudosas» en la lista.

No hace falta retocar nada, pero se puede: la sensibilidad, el margen y la limpieza de
manchas se aplican a todas las fotos, y hay varita, pincel y polígono para corregir una a mano.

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

## Cómo detecta el agua

El modelo está hecho para esta aplicación: un transformer de visión pequeño (TIPS ViT-S/14)
ajustado con fotos aéreas de inundaciones, ríos, costas y ciudades, y un decodificador que
conserva el detalle de las orillas. Mira cada foto por teselas de 504 px y una vez más
entera, para no perder el contexto. Después, un filtro guiado por los colores de la foto pega
el borde a la orilla.

Medido con cuatro fotos cenitales de dron marcadas a mano (IoU: 100 % sería coincidir en
todos los píxeles):

| | IoU |
| --- | --- |
| Vuelo del que el modelo no había visto ninguna foto | 77 – 94 % |
| Zonas no vistas, tras aprender de otras dos fotos del mismo vuelo | 92 – 96 % |

El modelo publicado aprendió de las cuatro. En fotos aéreas sin agua, también apartadas del
entrenamiento, marcó por error menos del 0,3 % de la superficie.

## Limitaciones

- La detección no es perfecta. Lo que peor lleva: agua turbia y lisa que llena toda la foto,
  sombras muy oscuras, charcos pequeños y agua tapada por árboles o basura.
- Cuenta con una gráfica compatible con WebGPU (Chrome, Edge y Safari recientes). Sin ella va
  por el procesador y tarda bastante más.
- Los navegadores no abren TIFF ni RAW/DNG: conviértelos antes a JPG.
- Los resultados se guardan 30 días en el navegador; los retoques a mano, no. Descarga las
  máscaras antes de cerrar la pestaña.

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

- `src/core/`: teselas, máscara, refinado de bordes, varita, PNG, metadatos JPEG y nombres.
  Sin interfaz.
- `src/detector.ts` y `src/detect.worker.ts`: análisis de cada foto, y vigilancia para que un
  fallo de la gráfica no detenga el lote.
- `src/engine-gpu.ts` y `src/core/shaders.ts`: la red en WebGPU. Antes de usarla comprueba que
  la gráfica da el resultado correcto. `src/engine-cpu.ts`: la misma red en el procesador, con
  ONNX Runtime Web.
- `src/store.ts`: resultados guardados, para reanudar.
- `src/media.worker.ts` y `src/masks.ts`: miniaturas y máscaras exportadas.
- `src/ui/`: editor, lista y diálogo de exportación.
- `scripts/modelo/`: cómo se entrena y se exporta el modelo de `public/models/`, que tiene su
  [propia licencia](public/models/NOTICE.md).
