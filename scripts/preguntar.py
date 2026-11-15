"""Sonda: hace una pregunta a un modelo local y enseña lo que devuelve además del texto.

Uso: uv run python scripts/preguntar.py "¿Qué es un albarán?"
     uv run python scripts/preguntar.py --ayuda
"""

import argparse
import math
import time
from pathlib import Path

import httpx
from pydantic import BaseModel

SERVIDOR = "http://localhost:11434"
MODELO = "lfm3:1.7b-q4_K_M"


class Alternativa(BaseModel):
    token: str
    logprob: float


class TokenGenerado(BaseModel):
    token: str
    top_logprobs: list[Alternativa] = []


class Mensaje(BaseModel):
    content: str


class Respuesta(BaseModel):
    message: Mensaje
    done_reason: str
    prompt_eval_count: int
    eval_count: int
    eval_duration: int
    logprobs: list[TokenGenerado] = []


def preguntar(texto: str, opciones: dict[str, float], *, probabilidades: bool) -> Respuesta:
    cuerpo: dict[str, object] = {
        "model": MODELO,
        "messages": [{"role": "user", "content": texto}],
        "stream": False,
        "think": False,
        "options": opciones,
    }
    if probabilidades:
        cuerpo |= {"logprobs": True, "top_logprobs": 3}

    respuesta = httpx.post(f"{SERVIDOR}/api/chat", json=cuerpo, timeout=300)
    respuesta.raise_for_status()
    return Respuesta.model_validate_json(respuesta.text)


def main() -> None:
    analizador = argparse.ArgumentParser(description="Pregunta a un modelo local.", add_help=False)
    analizador.add_argument("pregunta", nargs="?", help="el texto que se envía al modelo")
    analizador.add_argument("--ayuda", action="help", help="muestra esta ayuda")
    analizador.add_argument("--fichero", type=Path, help="lee la pregunta de un fichero")
    analizador.add_argument("--temperatura", type=float, help="cuánto azar al elegir cada token")
    analizador.add_argument("--semilla", type=int, help="fija el azar para repetir un resultado")
    analizador.add_argument("--limite", type=int, help="máximo de tokens de salida")
    analizador.add_argument("--contexto", type=int, help="tamaño de la ventana, en tokens")
    analizador.add_argument("--probabilidades", action="store_true", help="alternativas por token")
    argumentos = analizador.parse_args()

    texto: str = (
        argumentos.fichero.read_text(encoding="utf-8")
        if argumentos.fichero
        else argumentos.pregunta
    )
    nombres = {
        "temperature": argumentos.temperatura,
        "seed": argumentos.semilla,
        "num_predict": argumentos.limite,
        "num_ctx": argumentos.contexto,
    }
    opciones = {nombre: valor for nombre, valor in nombres.items() if valor is not None}

    inicio = time.perf_counter()
    respuesta = preguntar(texto, opciones, probabilidades=argumentos.probabilidades)
    segundos = time.perf_counter() - inicio

    print(respuesta.message.content.strip())
    print()
    velocidad = respuesta.eval_count / (respuesta.eval_duration / 1e9)
    print(
        f"entrada: {respuesta.prompt_eval_count} tokens · salida: {respuesta.eval_count} tokens · "
        f"fin: {respuesta.done_reason} · {segundos:.1f} s ({velocidad:.0f} tokens/s)"
    )
    for generado in respuesta.logprobs[:6]:
        alternativas = "  ".join(
            f"{alternativa.token!r} {math.exp(alternativa.logprob):.0%}"
            for alternativa in generado.top_logprobs
        )
        print(f"  {generado.token!r:>12}  ←  {alternativas}")


if __name__ == "__main__":
    main()
