# Exemplo de explicação com `observacoes_clinicas` (Módulo 3)

**Provedor:** mock · **Modelo:** mock-clinical · **Grounding válido:** True

**Notas clínicas:** Paciente de 54 anos, histórico familiar de câncer de mama (mãe), nódulo palpável endurecido em quadrante superior externo da mama direita; mamografia prévia BI-RADS 4. Sem queixas sistêmicas.

**Probabilidade de malignidade:** 1.000 (limiar 0.110) · alerta: True

## Explicação gerada

**Síntese da Triagem**
Probabilidade de malignidade de 100.0% frente ao limiar de decisão de 11.0% (especificidade >= 90%). Alerta de triagem: SIM (alerta de triagem acionado).

**Fatores Biométricos Determinantes (SHAP)**
Principais atributos: suavidade_erro_padrao, dimensao_fractal_erro_padrao, simetria_erro_padrao. Contribuições calculadas por SHAP local.

**Confiabilidade Estatística do Modelo (Recall e IC de Wilson)**
Recall no teste com IC de Wilson (95%): 89.3%–100.0%. Nota de suporte à decisão baseada no piso de especificidade de 90%.

**Conduta Clínica Sugerida**
Recomenda-se correlacionar com exame clínico e imagem e considerar biópsia; um resultado negativo não descarta malignidade. A decisão final é do médico. [mock:few_shot:de08185d]
