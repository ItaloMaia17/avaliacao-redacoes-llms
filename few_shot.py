"""Fixed few-shot examples and held-out essay selection."""

from __future__ import annotations

from typing import Any


FEW_SHOT_ESSAYS = {
    "o-brasil-e-os-imigrantes-no-mundo-contemporaneo::13.html": 560,
    "um-reu-deve-ou-nao-ser-preso-apos-a-condenacao-em-2-instancia::8.html": 880,
}


def prepare_few_shot_data(
    essays: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Return evaluation essays and fixed examples labeled by grader_b."""
    essays_by_key = {essay["essay_key"]: essay for essay in essays}
    if len(essays_by_key) != len(essays):
        raise ValueError("O arquivo contém essay_key duplicado.")

    examples = []
    for essay_key, expected_total in FEW_SHOT_ESSAYS.items():
        essay = essays_by_key.get(essay_key)
        if essay is None:
            raise ValueError(f"Redação few-shot não encontrada: {essay_key}")

        annotations = [
            annotation
            for annotation in essay.get("annotations", [])
            if annotation.get("reference") == "grader_b"
        ]
        if len(annotations) != 1:
            raise ValueError(
                f"Esperada uma anotação de grader_b para {essay_key}; "
                f"encontradas {len(annotations)}."
            )

        annotation = annotations[0]
        if annotation["total"] != expected_total:
            raise ValueError(
                f"Nota inesperada de grader_b para {essay_key}: "
                f"{annotation['total']} (esperada {expected_total})."
            )
        examples.append(
            (
                essay,
                {
                    "reference": "grader_b",
                    "total": annotation["total"],
                    "competencies": annotation["competencies"],
                },
            )
        )

    evaluation_essays = [
        essay for essay in essays
        if essay["essay_key"] not in FEW_SHOT_ESSAYS
    ]
    return evaluation_essays, examples
