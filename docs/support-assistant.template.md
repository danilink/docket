# Un asistente de soporte sobre la documentación de un producto

Responde preguntas de los clientes de un producto con lo que dice su documentación, citando de dónde sale cada respuesta, y dice que no lo sabe cuando la documentación no lo cuenta. Este diseño se apoya en un prototipo de un día sobre la documentación de Docket (`scripts/support_spike.py`); las cifras las genera `scripts/design_doc.py` desde `support/spike.json`.

## Requisitos, y lo que cambia cada uno

- **Unas 100 000 preguntas al mes** (supuesto). Cada una es una llamada al modelo con unos pocos fragmentos de documentación.
- **Alguien espera la respuesta.** La latencia importa más que en Docket: la respuesta se envía en *streaming* (1.5), y si el modelo no contesta, se dice al momento y se ofrece una persona; no hay cola de horas.
- **Lo peor no es "no lo sé", es inventar.** Una respuesta que la documentación no respalda cuesta más que una negativa. Esa es la barrera, como lo era el error silencioso en Docket.
- **La documentación cambia.** El índice se rehace por partes cuando cambia un documento, como el catálogo de la 7.2.
- **Las preguntas traen datos personales** (nombres, correos, números de pedido). Los registros guardan el tipo de resultado, no la pregunta (11.2, 11.5).

## El camino de una pregunta

```text
 pregunta del cliente
    │
    ▼
 recuperar k fragmentos ··············· embeddings
    ▼
 responder con citas ·················· modelo
    ▼
 comprobar las citas ·················· código
    ▼
 respuesta citada · "no lo sé" · a una persona

 alrededor: trazas por llamada · registro sin contenido · versión del índice y del prompt
            cortacircuitos · canario con pregunta conocida · dorado y puerta
```

## Lo que se lleva de Docket, y lo que cambia

| Pieza | En Docket | En el asistente |
|---|---|---|
| Embeddings y recuperación | catálogo (7) e histórico (8) | igual, sobre fragmentos de documentación |
| Respuesta con citas y su comprobación | histórico (8.3) | igual; la cita debe estar entre los fragmentos recuperados |
| Dataset dorado y puerta | albaranes con su lectura (5) | preguntas con las secciones que las responden, y preguntas sin respuesta |
| Barrera | error silencioso | respuesta sin respaldo en la documentación |
| "A revisión" | una persona revisa el albarán | "no lo sé" y una persona de soporte |
| Trazas, monitor, versión, sombra, canario | capítulo 11 | igual; la versión incluye la del índice |
| Cola | albaranes que esperan al modelo | no: quien pregunta no espera horas |

## Las cifras del prototipo

Sobre {{documents}} documentos de Docket ({{words}} palabras, {{chunks}} fragmentos), {{questions}} preguntas etiquetadas, {{unanswerable}} de ellas sin respuesta en la documentación, con `{{embedding_model}}` y `{{model}}`:

| Cifra | Valor |
|---|---|
| preguntas con respuesta cuyo fragmento llega entre los {{k}} primeros | {{found}} de {{answerable}} |
| preguntas sin respuesta a las que el modelo dice que no lo sabe | {{refused_right}} de {{unanswerable}} |
| negativas con el fragmento correcto delante | {{false_refusals}} |
| tokens por respuesta (mediana) | {{median_input}} de entrada, {{median_output}} de salida |
| segundos por respuesta con el modelo del curso (mediana) | {{median_seconds}} |
| respuestas sin cita o con una cita que no recibió | {{citation_problems}} de {{questions}} |
| respuestas cortadas por el límite de 300 tokens de salida | {{truncated}} |

Las respuestas sin cita del prototipo son las que se cortaron: el prompt pedía la cita al final, y el límite se la llevó. En el diseño, la cita va primero.

La similitud del mejor fragmento no separa las preguntas sin respuesta de las que sí la tienen: decir "no lo sé" lo decide el modelo con los fragmentos delante, y se comprueba con el dorado.

## Coste a 100 000 preguntas al mes

Con los tokens medios del prototipo y los precios de la tabla de Docket (2026-11-26): {{costs}}. Los tokens los contó el modelo del curso; con otro tokenizador serán otros.

## Plan de evaluación

1. **Un dataset dorado** de preguntas reales de soporte, cada una con todas las secciones que la responden (no solo una), un cuarto sin respuesta en la documentación, y algunos documentos con instrucciones plantadas.
2. **Dos medidas por separado**: la recuperación (¿llega el fragmento?) y la respuesta (¿dice lo que dice el fragmento, o se niega con razón?). Una buena recuperación no garantiza una buena respuesta: el prototipo se negó una vez con el fragmento correcto delante.
3. **Quién juzga**: el código comprueba las citas; una persona etiqueta las respuestas del dorado. Un juez con un modelo pequeño aprobaba todo (5.4).
4. **La puerta**: ninguna respuesta sin respaldo nueva; después, la sombra antes de cambiar de modelo o de índice.

## Lo que se deja para cuando pregunten

- Conversaciones de varios turnos y preguntas que dependen de la anterior.
- Varios idiomas: el prototipo ya mezcla documentación en inglés y preguntas en español.
- Ajustar un modelo: solo si el volumen lo pide y pasa la misma puerta (10).
