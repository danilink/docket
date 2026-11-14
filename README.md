# Docket

Compara pedidos, albaranes y facturas, y dice dónde no cuadran. Es el proyecto
que se construye a lo largo del curso "De Senior Developer a Senior AI Engineer".

## Arranque

```bash
uv sync
uv run fastapi dev          # http://localhost:8000, documentación en /docs
```

## Calidad

```bash
uv run ruff format --check . && uv run ruff check .
uv run pyright
uv run pytest --cov         # los tests lentos van aparte: uv run pytest -m lento
```

## Configuración

Variables de entorno con el prefijo `DOCKET_`, o un fichero `.env`. Ver `src/docket/ajustes.py`.

| Variable | Por defecto | Qué controla |
|---|---|---|
| `DOCKET_PLAZO` | 10 | Segundos de espera por intento de extracción |
| `DOCKET_CONCURRENCIA` | 20 | Extracciones en curso a la vez |
| `DOCKET_INTENTOS` | 3 | Intentos por documento |
| `DOCKET_ESPERA` | 1 | Segundos antes del segundo intento; se dobla en cada uno |
| `DOCKET_MAX_DOCUMENTOS` | 100 | Documentos por petición |

## Estructura

```
src/docket/
├── modelo.py        dominio: Linea, Pedido, Albaran, Factura
├── comparacion.py   dominio: comparar un pedido con su albarán
├── importes.py      dominio: importes con Decimal
├── lote.py          aplicación: lectura perezosa de lotes
├── extraccion.py    aplicación: extracción concurrente
├── ajustes.py       borde: configuración
└── api/             borde: servicio HTTP
```

Los imports van hacia dentro: el borde conoce la aplicación y el dominio; el dominio no conoce a nadie.
