# Docket en una página

Docket lee albaranes (texto, PDF y fotos), los compara con su pedido y decide: aceptar, mandar a una persona, rechazar o esperar a que el modelo vuelva. Este documento es lo que se dibuja en una pizarra y lo que se defiende con números. Las cifras no se escriben a mano: las genera `scripts/design_doc.py` desde los ficheros que el repo versiona.

## El camino de un albarán

```text
 albarán ──► filtro de texto ──► extractor ──► validación ──► SKU contra ──► comparación ──► decisión
 (texto,     sospechoso          (modelo)      y reparación   el catálogo    con el pedido   aceptado
  PDF,       (código)                          (código +      (embeddings)   (código)        a revisión
  foto)                                         modelo)                                      rechazado
                                                                                             en cola
     │                 │              │              │              │              │             │
     └─────────────────┴──── trazas por llamada · registro por decisión · versión de cada decisión ──┘
                                      │
              cortacircuitos y cola si el modelo no contesta · canario y /ready al arrancar
```

Lo que decide es código; el modelo solo lee. De unas 10 300 líneas de código, unas 1 400 (14%) están en los dos módulos que hablan con un modelo, prompts incluidos; el resto lo rodea.

## Las cifras

| Cifra | Valor | Fuente |
|---|---|---|
| golden dataset | 71 cases: 19 text, 52 PDFs and photos | `golden/cases.jsonl` (-) |
| read exactly (text) | 15/19 (79%, 57%-91%) | `evals/baseline.json` (lfm3:1.7b-q4_K_M, 2026-11-22) |
| silent errors (text) | 0/19 (0%, 0%-17%) | `evals/baseline.json` (lfm3:1.7b-q4_K_M, 2026-11-22) |
| seconds per note (text) | 6.3 | `evals/baseline.json` (lfm3:1.7b-q4_K_M, 2026-11-22) |
| read exactly (every kind) | 49/71 (69%, 58%-79%) | `evals/baseline-full.json` (lfm3:1.7b-q4_K_M, 2026-11-23) |
| silent errors (every kind) | 1/71 (1%, 0%-8%) | `evals/baseline-full.json` (lfm3:1.7b-q4_K_M, 2026-11-23) |
| seconds per note (every kind) | 22.9 | `evals/baseline-full.json` (lfm3:1.7b-q4_K_M, 2026-11-23) |
| model calls and tokens per note (every kind) | 1.6 calls, 723 in, 118 out | `evals/baseline-full.json` (lfm3:1.7b-q4_K_M, 2026-11-23) |
| exceptions agent | 0 wrong, 26 right, 6 to a person, 0 missed of 32 | `evals/agent-baseline.json` (lfm3:1.7b-q4_K_M) |
| agent calls and tokens per case | 5.0 calls, 521 in, 10 s | `evals/agent-baseline.json` (lfm3:1.7b-q4_K_M) |

## Las decisiones que se defienden primero

1. **La barrera es el error silencioso, no la tasa de aciertos.** Aceptar una cifra mal leída cuesta dinero y no lo ve nadie; mandar un albarán bueno a revisión cuesta un minuto. Un modelo nuevo no entra si añade uno solo (capítulo 5, puerta).
2. **El modelo lee; el código compara y decide.** La comparación con el pedido, las reglas de revisión y los importes son código determinista y probado (capítulos 0 y 3).
3. **Lo que sale del modelo se valida, y lo dudoso va a una persona.** Esquema estricto, reparación con límite, texto sospechoso, autocorrecciones del propio albarán (capítulos 3 y 10).
4. **Se mide antes de cambiar y se vigila después.** Dataset dorado y puerta antes; registro sin contenido, sombra y canario después (capítulos 5 y 11).
5. **Ningún albarán se pierde.** Lo que el modelo no leyó espera en una cola, y un modelo colgado no bloquea al resto (capítulo 11).
6. **Una instalación incompleta no arranca.** El perfil de producción exige cada pieza, y un canario con respuesta conocida demuestra que el modelo lee antes del primer albarán (11.6).

## Lo que se deja para cuando pregunten

- El asistente sobre el histórico (RAG y cifras por SQL, capítulo 8) y el agente de excepciones con aprobación humana (capítulo 9).
- El modelo ajustado: más rápido y con menos tokens, no adoptado porque añade errores silenciosos (capítulo 10).
- Costes con un proveedor de pago y el enrutado por dificultad (capítulo 6).
