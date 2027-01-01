# Meta agent from scratch

Um agente que cria outros agentes: ele escreve o código de um pipeline de LLMs, testa em problemas do LeetCode, guarda o resultado e usa o histórico para propor o próximo. Roda com modelos locais no Ollama.

A ideia segue o **Meta Agent Search**, do paper [Automated Design of Agentic Systems](https://arxiv.org/abs/2408.08435) (Hu, Lu e Clune, ICLR 2025). É uma versão pequena para estudo, não uma reprodução dos resultados.

## Como rodar

Você precisa do [uv](https://docs.astral.sh/uv/) e do [Ollama](https://ollama.com) com pelo menos um modelo.

```bash
uv sync
uv run pytest                                          # testes, sem modelo
uv run descobrir_melhor_arquitetura.py --tentativas 10
```

Para um teste rápido, com modelos menores:

```bash
uv run descobrir_melhor_arquitetura.py --tentativas 1 --runs 1 \
  --model ollama:qwen3-coder:latest --agent-models ollama:gemma3:4b ollama:gemma3:12b
```

Opcional: `uv run create_manual_agents.py` testa três agentes feitos à mão e coloca no histórico como ponto de partida. Eles usam `gemma3:12b`, `gemma3:27b`, `qwen3:14b`, `qwen3:30b` e `qwen3:32b`.

> **Cuidado:** o código gerado pelos modelos roda no seu computador, com a sua permissão. As soluções rodam em um processo separado e com limite de tempo, mas isso não é uma sandbox. Os pipelines rodam no próprio processo da busca.

## Como funciona

1. O meta-agente recebe o histórico: os 3 melhores agentes, 1 sorteado e os 3 piores resultados mais recentes, com os erros.
2. Ele propõe um agente novo, com nome, raciocínio e código.
3. Revisa a proposta duas vezes, procurando novidade e erros.
4. Se o agente falhar ao rodar, recebe a mensagem de erro e corrige, até 5 vezes.
5. O agente é testado em 6 problemas e entra no histórico.
6. No final, o melhor agente é medido em 3 problemas que a busca nunca usou.

Um problema só conta como resolvido se passar em todos os testes, inclusive no último, que o agente não vê.

## Comparação com o paper

| | Paper | Aqui |
|---|---|---|
| Agentes definidos em código | sim | sim |
| Duas revisões antes do teste | sim | sim |
| Até 5 correções quando há erro | sim | sim |
| Problemas separados para a medição final | sim | sim, mas só 3 |
| Histórico no prompt | completo | uma seleção, para caber em modelos locais |
| Agentes iniciais | sempre usados no artigo | opcionais |
| Domínios | ARC, leitura, matemática, ciências e outros | 9 problemas do LeetCode |

Com tão poucos problemas, o resultado serve para ver a busca funcionando, não para dizer qual arquitetura é melhor. Os problemas também são famosos, e os modelos provavelmente já os viram no treino.

## Resultado de um teste curto

Em 01/01/2027, com `qwen3-coder` como meta-agente, 3 tentativas e 1 execução cada, em um M1 Ultra:

| Agente | Problemas da busca | Problemas reservados | Tempo por problema |
|---|---|---|---|
| Tentativa 1 | 4/6 | não medido | 49 s |
| Tentativa 2 | 6/6 | não medido | 49 s |
| Tentativa 3 | 6/6 | 3/3 | 47 s |
| `qwen3-coder` sozinho, sem agentes | 6/6 | 3/3 | 4 s |

O ciclo funciona, mas **o teste não mostra aprendizado**. Os agentes 1 e 2 têm o mesmo código, então a diferença entre eles é só variação do modelo. E o modelo sozinho acerta tudo, umas 12 vezes mais rápido. Para a busca ter o que melhorar, os problemas precisam ser mais difíceis ou os modelos dos agentes, mais fracos.

## Sobre o histórico antigo

`agent_history.json` tem as 60 tentativas de 2025. **As notas dele não são confiáveis:**

- o testador não importava `List` e se confundia com classes, o que derrubou 371 das 1.215 tentativas de solução;
- os agentes recebiam todos os testes, com as respostas.

Por isso a busca agora grava em `agent_history_v2.json`. O arquivo antigo fica só como registro.

## Arquivos

- `descobrir_melhor_arquitetura.py`: a busca completa
- `llm_meta_agent.py`: o meta-agente
- `llm_agent.py`: o agente básico que os pipelines usam
- `code_runner.py`: roda e confere as soluções
- `show_best_agents.py`: mostra os melhores do histórico
