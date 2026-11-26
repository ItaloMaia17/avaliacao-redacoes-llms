"""
Construção dos prompts para as 6 condições do desenho fatorial 3x2
(Seção 3.4 da metodologia).

Inclui opcionalmente as rubricas de cada competência — recomendado para
melhorar a qualidade da avaliação, especialmente na avaliação por competências
e em CoT.
"""

from __future__ import annotations

import json
from typing import Any

from competencies import (
    N_COMPETENCIES,
    VALID_SCORES,
    format_rubrics_for_prompt,
)

TECHNIQUES = ("zero-shot", "few-shot", "cot")
STRUCTURES = ("holistica", "estruturada")

REQUIRED_ESSAY_FIELDS = ("supporting_text", "prompt", "essay_text")


def _essay_block(
    essay: dict[str, Any],
    essay_label: str = "Redação a ser avaliada",
    essay_tag: str = "redacao",
) -> str:
    """Monta o bloco com texto motivador, proposta e redação.

    Cada parte vem entre tags para delimitar claramente o que é conteúdo
    (e não instrução). O rótulo e a tag da redação são parametrizáveis para
    distinguir as redações dos exemplos few-shot da redação-alvo.
    """
    missing = [f for f in REQUIRED_ESSAY_FIELDS if f not in essay]
    if missing:
        raise KeyError(f"Redação sem os campos obrigatórios: {missing}")

    return (
        f"<texto_motivador>\n{essay['supporting_text']}\n</texto_motivador>\n\n"
        f"<proposta>\n{essay['prompt']}\n</proposta>\n\n"
        f"{essay_label}:\n<{essay_tag}>\n{essay['essay_text']}\n</{essay_tag}>\n"
    )


def _displayed_scores(ex_scores: dict[str, Any], structure: str) -> dict[str, Any]:
    """Notas do exemplo no MESMO formato do schema de saída da condição."""
    if structure == "holistica":
        return {"nota_final": ex_scores["total"]}
    return {
        f"competencia_{index}": score
        for index, score in enumerate(ex_scores["competencies"], start=1)
    }


def _output_schema_instructions(
    structure: str, technique: str, include_rubrics: bool = True
) -> str:
    """Instruções sobre o formato esperado da resposta (JSON)."""
    if structure == "holistica":
        if technique == "cot":
            criterio_global = (
                "da proposta e dos critérios das rubricas"
                if include_rubrics
                else "da proposta"
            )
            return (
                "Responda SOMENTE em JSON válido, sem texto antes ou depois, no formato:\n"
                '{"raciocinio": "<justificativa em 3 etapas, de 1 a 5 frases cada: 1) evidência da redação; '
                f'2) análise global à luz {criterio_global}; 3) conclusão que sustenta a nota>", '
                '"nota_final": '
                '<múltiplo de 40 entre 0 e 1000, inclusive>}'
            )
        return (
            "Responda SOMENTE em JSON válido, sem texto antes ou depois, no formato:\n"
            '{"nota_final": <múltiplo de 40 entre 0 e 1000, inclusive>}'
        )

    if technique == "cot":
        campos = ",\n".join(
            f'  "competencia_{i}": {{"raciocinio": "<justificativa em 3 etapas, de 1 a 5 frases cada: '
            f'1) evidência textual; 2) comparação com a rubrica desta competência; '
            f'3) conclusão que sustenta a nota>", '
            f'"nota": <um dos valores {sorted(VALID_SCORES)}>}}'
            for i in range(1, N_COMPETENCIES + 1)
        )
    else:
        campos = ",\n".join(
            f'  "competencia_{i}": <um dos valores {sorted(VALID_SCORES)}>'
            for i in range(1, N_COMPETENCIES + 1)
        )

    return (
        "Responda SOMENTE em JSON válido, sem texto antes ou depois, "
        "no formato:\n"
        "{\n" + campos + "\n}"
    )


def build_prompt(
    essay: dict[str, Any],
    technique: str,
    structure: str,
    few_shot_examples: list[tuple[dict[str, Any], dict[str, Any]]] | None = None,
    include_rubrics: bool = True,
) -> dict[str, str]:
    """Monta o prompt (system + user) para uma das 6 condições experimentais.

    Args:
        essay: redação a avaliar, com campos: essay_text, supporting_text, prompt, etc.
        technique: "zero-shot", "few-shot", ou "cot"
        structure: "holistica" (avaliação global, nota única) ou
                   "estruturada" (avaliação por competências)
        few_shot_examples: lista de tuplas (redação_exemplo, notas_exemplo).
                          Fixas e idênticas para todos os modelos.
        include_rubrics: se True (padrão), inclui as rubricas completas no system prompt
                (nas duas estruturas, conforme o código atual).
                Adiciona ~1.200 tokens.

    Returns:
        dict com chaves "system" e "user" — pronto para chamar a API.
    """
    if technique not in TECHNIQUES:
        raise ValueError(f"technique deve ser um de {TECHNIQUES}")
    if structure not in STRUCTURES:
        raise ValueError(f"structure deve ser um de {STRUCTURES}")

    system_parts = [
        "Você é um avaliador especializado em correção de redações do ENEM.",
        "Avalie a redação segundo a matriz de referência do ENEM.",
    ]

    # Rubricas completas (opcional, mas recomendado)
    if include_rubrics:
        system_parts.append(format_rubrics_for_prompt(include_full=True))

    if structure == "estruturada":
        structured_instruction = (
            "Atribua uma nota individual para cada competência, dentro do "
            f"conjunto de valores válidos {sorted(VALID_SCORES)}."
        )
        if technique != "cot":
            structured_instruction += " Não forneça justificativas, explicações ou comentários."
        system_parts.append(structured_instruction)
    else:
        system_parts.append(
            "Atribua uma única nota geral à redação, na escala de 0 a 1000, "
            "em intervalos de 40 pontos (múltiplos de 40), "
            "sem decompor a avaliação por competência."
        )

    if technique == "cot":
        if structure == "holistica":
            compare_with = (
                "a proposta e com os critérios das rubricas, de forma global"
                if include_rubrics
                else "a proposta"
            )
        else:
            compare_with = (
                "a rubrica da competência avaliada"
                if include_rubrics
                else "os critérios da competência avaliada"
            )
        tamanho = (
            "80 a 120 palavras"
            if structure == "holistica"
            else "80 a 120 palavras por competência"
        )
        system_parts.append(
            "Antes de decidir a(s) nota(s), produza no campo \"raciocinio\" uma "
            "justificativa explícita e verificável em três etapas numeradas, "
            "com 1 a 5 frases em cada etapa: "
            "(1) indique evidência concreta presente na redação; "
            f"(2) compare essa evidência com {compare_with}; "
            "(3) conclua qual nível/nota é sustentado por essa comparação. "
            "Na avaliação por competências, faça essa análise separadamente para cada "
            "competência e use somente a rubrica correspondente. Na avaliação "
            "global, considere a redação como um todo e justifique uma única nota. "
            "Não invente evidências nem critérios, não contradiga a nota escolhida e "
            f"mantenha cada justificativa com {tamanho}, sem ser prolixo, em uma única "
            "linha, sem quebras de linha literais ou aspas não escapadas dentro das "
            "strings JSON. Não inclua texto fora do JSON solicitado."
        )

    system_parts.append(_output_schema_instructions(structure, technique, include_rubrics))
    system_prompt = "\n\n".join(system_parts)

    # User prompt
    user_parts: list[str] = []
    if technique == "few-shot":
        if not few_shot_examples:
            raise ValueError(
                "technique='few-shot' exige `few_shot_examples` "
                "(2 exemplos fixos, com nota 560 e 880)."
            )
        user_parts.append("Exemplos de redações já corrigidas:\n")
        for i, (ex_essay, ex_scores) in enumerate(few_shot_examples, start=1):
            user_parts.append(
                f"--- Exemplo {i} ---\n"
                f"{_essay_block(ex_essay, f'Redação do exemplo {i}', 'redacao_exemplo')}\n"
                f"Notas atribuídas por {ex_scores['reference']}: "
                f"{json.dumps(_displayed_scores(ex_scores, structure), ensure_ascii=False)}\n"
            )
        user_parts.append("--- Fim dos exemplos ---\n")
        user_parts.append("Agora, avalie a redação abaixo (não é um dos exemplos):\n")

    user_parts.append(_essay_block(essay))
    user_parts.append(
        "Avalie agora a redação acima, seguindo exatamente o formato JSON "
        "definido nas instruções."
    )
    user_prompt = "\n".join(user_parts)

    return {"system": system_prompt, "user": user_prompt}


ALL_CONDITIONS = [
    (technique, structure) for technique in TECHNIQUES for structure in STRUCTURES
]
