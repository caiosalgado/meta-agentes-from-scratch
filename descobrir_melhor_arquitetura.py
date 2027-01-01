#!/usr/bin/env python3
"""
Busca arquiteturas de agentes e mede a melhor em problemas que a busca não viu.

    uv run descobrir_melhor_arquitetura.py --tentativas 10
    uv run descobrir_melhor_arquitetura.py --tentativas 1 --runs 1 --model ollama:qwen3:14b --agent-models ollama:gemma3:4b
"""

import argparse

from llm_meta_agent import LLM_Meta_Agent

TAREFA = ("Descubra a arquitetura de agentes ou pipeline com múltiplos agentes que resolve o maior número "
          "de desafios do LeetCode no menor tempo possível")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tentativas", type=int, default=25, help="agentes a criar")
    parser.add_argument("--runs", type=int, default=LLM_Meta_Agent.DEFAULT_TEST_RUNS, help="execuções por agente")
    parser.add_argument("--model", default="ollama:qwen3:32b", help="modelo do meta-agente")
    parser.add_argument("--agent-models", nargs="+", help="modelos que os agentes podem usar")
    parser.add_argument("--historico", default="agent_history_v2.json")
    args = parser.parse_args()

    meta_agent = LLM_Meta_Agent(model=args.model, temperatura=0.6, history_file=args.historico,
                                agent_models=args.agent_models)

    for i in range(args.tentativas):
        print(f"\nTentativa {i + 1}/{args.tentativas}")
        result = meta_agent.create_and_evaluate_agent(TAREFA, runs=args.runs)
        if result["success"]:
            performance = result["performance"]
            print(f"✅ {result['agent']['name']}: {performance['accuracy']:.1f}% - {performance['avg_execution_time']:.1f}s")
        else:
            print(f"❌ {result['error']}: {result['details']['erro']}")

    best = next(iter(meta_agent.list_top_agents(1)), None)
    if best is None or best["performance"]["accuracy"] == 0:
        raise SystemExit("Nenhum agente funcional. Nada para medir nos problemas reservados.")

    final = meta_agent.test_agent_pipeline(best["config"]["code"], best["name"], runs=args.runs, held_out=True)
    print(f"\n🏁 Melhor agente: {best['name']}")
    print(f"   Problemas da busca:     {best['performance']['accuracy']:.1f}%")
    print(f"   Problemas reservados:   {final['accuracy']:.1f}%")


if __name__ == "__main__":
    main()
