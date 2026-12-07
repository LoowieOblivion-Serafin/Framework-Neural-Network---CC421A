# Entrega final (Typst)

Documentos de la entrega del 07/12/2026, compuestos en Typst. Están separados de `parcial_ia/`, que contiene el avance.

| Documento | Fuente | PDF |
|---|---|---|
| Informe final unificado | `informe/informe.typ` + `informe/secciones/*.typ` | `informe/informe.pdf` |
| Diapositivas del equipo (4 bloques, Touying 0.6.1) | `diapositivas/diapositivas.typ` | `diapositivas/diapositivas.pdf` |
| Notas de exposición de Aarón (bloque 3) | `notas/notas_exposicion_aaron.typ` | `notas/notas_exposicion_aaron.pdf` |

`comun/` guarda lo compartido: la plantilla `lib.typ` (copiada de `parcial_ia/`), los datos de los integrantes (`meta.typ`), `estilo.typ` (tablas y figuras), el logo y `refs.bib`.

## Compilar

Desde `entrega_final/`, con la raíz del repositorio como `--root`, porque las figuras se leen de `results/figures/` y el Anexo A se lee de `results/gradcheck.md`:

```bash
typst compile --root .. informe/informe.typ informe/informe.pdf
typst compile --root .. diapositivas/diapositivas.typ diapositivas/diapositivas.pdf
typst compile --root .. notas/notas_exposicion_aaron.typ notas/notas_exposicion_aaron.pdf
```

Requiere Typst ≥ 0.13 y el paquete `@preview/touying:0.6.1`, que se descarga solo la primera vez.

## Origen del contenido del informe

| Sección | Base |
|---|---|
| Resumen, Introducción, Conclusiones | redactados a partir de los JSON, `RESULTADOS_FINALES.md` y `docs/INFORME_ANEXOS_Y_AUDITORIA.md` (B.1, B.2) |
| 2. Diseño, retropropagación y verificación | `docs/INFORME_SECCION_AMIR.md` |
| 3. Inicialización, recurrentes y regularización | `Tarea-Alvaro.md` §2–3, `results/exp_varianza.json`, `exp_bptt_gradiente.json`, `exp_regularizacion.json`, bitácora (caso 1) |
| 4. Optimizadores, atención y modelos de lenguaje | `docs/INFORME_SECCION_AARON.md`; se quitó la prueba con η = 10⁻², que no está guardada en `results/` |
| 5. Convolución y resultados finales | `docs/INFORME_SECCION_JAREM.md` |
| 6. Limitaciones | unión de las tres secciones |
| Anexo A (H2) | se genera al compilar desde `results/gradcheck.md` |
| Anexo B (bitácora) | `docs/INFORME_ANEXOS_Y_AUDITORIA.md`, parte A |

Las referencias «Ec. N», «Tabla N» y «Sec. 3.x» remiten a la numeración del avance. Si cambia algún JSON de `results/`, hay que revisar las cifras del texto: solo el Anexo A se actualiza solo.
