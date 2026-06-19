# GLM-OCR — Inferencia Local con HuggingFace

Proyecto para descargar y ejecutar **[GLM-OCR](https://huggingface.co/zai-org/GLM-OCR)** de forma local usando `transformers` y `uv`.

GLM-OCR es un modelo multimodal de 0.9B parámetros para reconocimiento óptico de caracteres en documentos complejos. Soporta reconocimiento de texto, tablas, fórmulas matemáticas y extracción de información estructurada en JSON.

---

## Requerimientos de Hardware

| Componente | Mínimo requerido                              |
|------------|-----------------------------------------------|
| RAM        | 8 GB (el modelo ocupa ~5 GB en CPU/float32)   |
| RAM        | 16 GB recomendado para mayor comodidad        |
| Disco      | 4 GB libres para el modelo descargado         |
| GPU        | Opcional — ver nota abajo                     |

> **Sobre la GPU:** la inferencia corre en **CPU por defecto**. GLM-OCR necesita ~8 GB de memoria total durante la inferencia (modelo + activaciones del encoder visual), por lo que GPUs con menos de 8 GB de VRAM (como la GTX 1060 de 6 GB) no son suficientes para ejecutarlo en GPU. Si tenés una GPU con 8 GB o más de VRAM, podés adaptar el notebook cambiando `device_map="cpu"` por `device_map="auto"` y `torch_dtype=torch.float32` por `torch_dtype=torch.bfloat16`.

---

## Requisitos de Software

- [uv](https://docs.astral.sh/uv/) >= 0.11
- Python 3.11
- Driver NVIDIA >= 525 (CUDA 12.x) — solo si querés usar GPU

---

## Instalación

```bash
# 1. Clonar o descargar el proyecto
git clone <url-del-repositorio>
cd modelos_huggingface

# 2. Instalar dependencias
uv sync
```

`uv sync` crea automáticamente el entorno virtual `.venv/` e instala todas las dependencias. PyTorch se descarga desde el índice oficial con soporte CUDA 12.4 (compatible con drivers NVIDIA 12.x).

---

## Uso

### Paso 1 — Descargar el modelo

Ejecuta el notebook `notebooks/00_download_model.ipynb`. Descarga el modelo desde HuggingFace Hub y lo guarda en `model_code/` (~2.5 GB en disco).

```bash
uv run jupyter notebook notebooks/00_download_model.ipynb
```

Solo es necesario hacerlo una vez.

### Paso 2 — Ejecutar inferencia

Abre el notebook principal `notebooks/01_run_glm_ocr.ipynb`:

```bash
uv run jupyter notebook notebooks/01_run_glm_ocr.ipynb
```

Ejecuta las celdas en orden. El modelo carga en RAM (~5 GB) y la inferencia tarda entre 30 y 90 segundos por imagen dependiendo del hardware.

El notebook incluye ejemplos para cada tipo de tarea:

| Tarea                          | Prompt                               | Formato de salida |
|--------------------------------|--------------------------------------|-------------------|
| Reconocimiento de texto        | `Text Recognition:`                  | Texto plano       |
| Reconocimiento de tablas       | `Table Recognition:`                 | HTML              |
| Reconocimiento de fórmulas     | `Formula Recognition:`               | LaTeX / texto     |
| Extracción estructurada (JSON) | Esquema JSON en chino (ver celda 7)  | JSON              |

Para probar con tus propias imágenes, cópialas a la carpeta `images/` y actualizá la variable `IMAGE_PATH` en el notebook.

---

## Estructura del Proyecto

```
modelos_huggingface/
├── images/                      # Imágenes de prueba
│   └── candy.JPG
├── model_code/                  # Modelo descargado (generado por notebook 00)
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── ...
├── notebooks/
│   ├── 00_download_model.ipynb  # Descarga el modelo desde HuggingFace Hub
│   └── 01_run_glm_ocr.ipynb     # Inferencia local con ejemplos completos
├── pyproject.toml
└── uv.lock
```

---

## Dependencias Principales

| Paquete           | Versión mínima | Descripción                                        |
|-------------------|----------------|----------------------------------------------------|
| `torch`           | 2.5.0          | Framework de deep learning (índice CUDA 12.4)      |
| `torchvision`     | 0.20.0         | Requerido por el encoder visual de GLM-OCR         |
| `transformers`    | 5.12.1         | Carga y ejecución del modelo                       |
| `accelerate`      | 1.0.0          | Requerido por transformers para gestión de memoria |
| `huggingface-hub` | 1.20.1         | Descarga de modelos desde HuggingFace              |
| `pillow`          | 11.0.0         | Procesamiento y visualización de imágenes          |
| `ipykernel`       | 7.3.0          | Soporte para Jupyter Notebooks                     |
