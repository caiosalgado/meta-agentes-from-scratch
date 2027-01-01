#!/usr/bin/env python3
"""
LLM Meta Agent - Agente que cria outros agentes
Gera pipelines inteligentes de agentes LLM para maximizar performance
"""

import json
import time
import random
import fcntl
import re
import shutil
import typing
import urllib.request
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import aisuite as ai
from llm_agent import LLM_Agent, public_problem

# Problemas que a busca nunca usa: servem só para medir o melhor agente no final
HELD_OUT_PROBLEMS = ("romanToInt", "maxArea", "findMedianSortedArrays")

EXAMPLE_CODE = '''from typing import Any, Dict
from llm_agent import LLM_Agent

def solve_problem(problem_data: Dict[str, Any]) -> Dict[str, Any]:
    analyzer = LLM_Agent(
        role="Edge Case Extractor",
        instruction="Liste até 5 edge cases críticos.",
        arquitetura_resposta={"edge_cases": "list"},
        temperatura=0.5,
        model="%(model)s"
    )
    analysis = analyzer.generate_response(problem_data)

    coder = LLM_Agent(
        role="Code Generator",
        instruction="Escreva a função pedida em Python, tratando os edge cases listados.",
        arquitetura_resposta={"code": "string"},
        temperatura=0.2,
        arquitetura_respostas_anteriores=[analysis],
        model="%(model)s"
    )
    result = coder.generate_response(problem_data)
    return {"code": result["code"]}
'''


def installed_ollama_models() -> List[str]:
    """Modelos locais instalados no Ollama, sem os de embedding, OCR e nuvem."""
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as response:
            names = [model["name"] for model in json.load(response)["models"]]
    except OSError:
        return []
    return [f"ollama:{name}" for name in names if not re.search(r"embed|ocr|cloud", name)]


def load_problems(held_out: bool = False, path: str = "leetcode_problems.json") -> List[Dict[str, Any]]:
    """Problemas da busca ou, com held_out=True, os reservados para a medição final."""
    with open(path, encoding="utf-8") as f:
        problems = json.load(f)["problems"]
    return [p for p in problems if (p["id"] in HELD_OUT_PROBLEMS) == held_out]


class LLM_Meta_Agent:
    """
    Meta-agente que cria outros agentes LLM especializados.
    
    Aprende com histórico de performance e cria pipelines inteligentes
    combinando múltiplos agentes para maximizar acurácia.
    """
    
    # CONFIGURAÇÕES CENTRALIZADAS
    DEFAULT_TEST_RUNS = 3  # Número padrão de execuções para teste de agentes
    REFLECTIONS = 2  # Revisões do desenho antes do teste (ADAS, seção 3)
    MAX_REPAIRS = 5  # Tentativas de corrigir um agente que dá erro (ADAS, seção 3)
    
    # SYSTEM PROMPT ÚNICO - SOURCE OF TRUTH
    SYSTEM_PROMPT = """Você é um especialista em engenharia de agentes de IA.

----------------------------------------------------------------
1. FORMATO OBRIGATÓRIO DA RESPOSTA
----------------------------------------------------------------
- Responda **EXCLUSIVAMENTE** com um objeto JSON válido:
  - **Sem** markdown, comentários ou texto fora das chaves.
  - **Sem** vírgulas finais, sem campos extras.
- O objeto deve conter **exatamente** estas chaves, nesta ordem:

  {
    "name":       "string",
    "pensamento": "string",
    "code":       "string"
  }

----------------------------------------------------------------
2. REGRAS PARA O CAMPO `"code"`
----------------------------------------------------------------
1. Deve compilar em **Python 3.11** sem dependências externas.  
2. Inclua **todos** os imports necessários:  
   `from typing import List, Dict, Optional, Any`  
3. Defina a função `solve_problem(problem_data)` que **sempre** retorna  
   `{"code": "...python..."}`.  
4. Não inclua blocos markdown (```python), nem texto extra.  
5. Escape **sempre**:
   - Quebras de linha com `\\n`
   - Aspas internas com `\\\"`
   - Barras invertidas com `\\\\`

----------------------------------------------------------------
3. REFERÊNCIA RÁPIDA — Classe LLM_Agent e chaining
----------------------------------------------------------------
```python
class LLM_Agent:
    def __init__(
        self,
        role: str,
        instruction: str,
        arquitetura_resposta: Dict[str,str],
        temperatura: float = 0.7,
        arquitetura_respostas_anteriores: Optional[List[Dict[str,str]]] = None,
        model: str = "ollama:qwen3:4b"
    ): ...
    def generate_response(self, input_dict: Dict[str,Any]) -> Dict[str,Any]: ...

Uso básico:

agent = LLM_Agent(
    role="Role Name",
    instruction="Some instruction",
    arquitetura_resposta={"code":"string"},
    temperatura=0.2,
    arquitetura_respostas_anteriores=[prev_out],
    model="ollama:qwen3:32b"
)
out = agent.generate_response(problem_data)
# out terá exatamente {'code': '...'}

Encadeamento:

# 1) Extrai edge cases
analyzer = LLM_Agent(..., arquitetura_resposta={"edge_cases":"list"}, ...)
analysis = analyzer.generate_response(problem_data)

# 2) Gera código
coder = LLM_Agent(
    ..., 
    arquitetura_resposta={"code":"string"},
    arquitetura_respostas_anteriores=[analysis],
    ...
)
result = coder.generate_response(problem_data)


⸻

	4.	STRINGS MULTI-LINHA NO instruction

⸻

	•	Errado (gera SyntaxError):

instruction = f"Forneça análise:\n
1. Tipo de problema\n
2. Restrições"


	•	Certo (parênteses + \n explícito):

instruction = (
    "Forneça análise:\n"
    "1. Tipo de problema\n"
    "2. Restrições\n"
    "3. Casos de borda\n"
)


	•	Certo (aspas triplas):

instruction = f'''Forneça análise:
1. Tipo de problema
2. Restrições
3. Casos de borda
'''


⸻

	5.	EXEMPLO COMPLETO DE SAÍDA

@@EXEMPLO@@

"""

    def __init__(self, 
                 model: str = "ollama:qwen3:32b",
                 history_file: str = "agent_history_v2.json",
                 temperatura: float = 0.3,
                 agent_models: Optional[List[str]] = None):
        """
        Inicializa o Meta-Agente que cria outros agentes.
        
        Args:
            model: Modelo LLM para o meta-agente
            history_file: Arquivo para persistir histórico de agentes
            temperatura: Temperatura para geração de novos agentes
            agent_models: Modelos que os agentes criados podem usar (padrão: os instalados no Ollama)
        """
        self.model = model
        self.temperatura = temperatura
        self.history_file = Path(history_file)
        self.agent_history = self._load_history()
        
        # Modelos disponíveis para criação de agentes
        self.available_models = agent_models or installed_ollama_models() or [model]
        
        # Cliente AI para o meta-agente
        self.client = ai.Client()
        self.client.configure({
            "ollama": {"timeout": 500}
        })
        
        # Arquitetura de resposta do meta-agente
        self.arquitetura_resposta = {
            "name": "Nome descritivo do agente/pipeline",
            "pensamento": "Raciocínio sobre por que esta arquitetura vai funcionar",
            "code": "Código Python executável para criar e executar o(s) agente(s)"
        }
    
    def _acquire_file_lock(self, timeout: int = 30) -> bool:
        """Adquire lock exclusivo no arquivo JSON."""
        start_time = time.time()
        lock_file = self.history_file.with_suffix('.lock')
        
        while time.time() - start_time < timeout:
            try:
                self.lock_fd = open(lock_file, 'w')
                fcntl.flock(self.lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                
                # Escrever info do processo no lock
                import os
                self.lock_fd.write(f"PID:{os.getpid()}:TIME:{time.time()}\n")
                self.lock_fd.flush()
                
                return True
            except (IOError, OSError):
                if hasattr(self, 'lock_fd'):
                    self.lock_fd.close()
                # Aguardar com jitter para evitar thundering herd
                time.sleep(0.1 + random.uniform(0, 0.1))
        
        return False
    
    def _release_file_lock(self):
        """Libera o lock do arquivo."""
        try:
            if hasattr(self, 'lock_fd'):
                fcntl.flock(self.lock_fd.fileno(), fcntl.LOCK_UN)
                self.lock_fd.close()
            
            lock_file = self.history_file.with_suffix('.lock')
            if lock_file.exists():
                lock_file.unlink()
        except Exception as e:
            print(f"⚠️ Erro ao liberar lock: {e}")
    
    def _load_history(self) -> List[Dict[str, Any]]:
        """Carrega histórico de agentes do arquivo JSON."""
        if self.history_file.exists():
            try:
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Erro ao carregar histórico: {e}")
                return []
        return []
    
    def _save_history(self):
        """Salva histórico com file locking e operação atômica."""
        if not self._acquire_file_lock():
            print("⚠️ Não foi possível adquirir lock para salvar histórico")
            return False
        
        try:
            # Recarregar dados mais recentes antes de salvar (merge)
            current_data = []
            if self.history_file.exists():
                try:
                    with open(self.history_file, 'r', encoding='utf-8') as f:
                        current_data = json.load(f)
                except Exception as e:
                    print(f"⚠️ Erro ao recarregar histórico: {e}")
                    current_data = []
            
            # Merge: adicionar apenas agentes que não existem
            existing_ids = {agent.get("agent_id") for agent in current_data}
            new_agents_added = 0
            
            for agent in self.agent_history:
                if agent.get("agent_id") not in existing_ids:
                    current_data.append(agent)
                    new_agents_added += 1
            
            # Salvar usando operação atômica (write + rename)
            temp_file = self.history_file.with_suffix('.tmp')
            
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(current_data, f, indent=2, ensure_ascii=False)
            
            # Operação atômica: renomear arquivo temporário
            shutil.move(str(temp_file), str(self.history_file))
            
            # Atualizar histórico local
            self.agent_history = current_data
            
            if new_agents_added > 0:
                print(f"💾 Histórico salvo: {new_agents_added} novos agentes adicionados")
            
            return True
            
        except Exception as e:
            print(f"❌ Erro ao salvar histórico: {e}")
            return False
        finally:
            self._release_file_lock()
    
    def _generate_agent_id(self) -> str:
        """Gera ID único de forma thread-safe."""
        # Recarregar histórico para pegar IDs mais recentes
        if self._acquire_file_lock(timeout=10):
            try:
                current_history = []
                if self.history_file.exists():
                    with open(self.history_file, 'r', encoding='utf-8') as f:
                        current_history = json.load(f)
                
                if not current_history:
                    return "001"
                
                last_id = max([int(agent.get("agent_id", "0")) for agent in current_history])
                return f"{last_id + 1:03d}"
                
            except Exception as e:
                print(f"⚠️ Erro ao gerar ID: {e}")
                # Fallback: usar timestamp
                return f"{int(time.time()) % 1000:03d}"
            finally:
                self._release_file_lock()
        else:
            # Fallback se não conseguir lock: usar timestamp
            return f"{int(time.time()) % 1000:03d}"
    
    def get_functional_examples(self, top_n: int = 3) -> str:
        """
        Retorna exemplos de agentes funcionais (top 3 por acurácia + 1 aleatório).
        Em caso de empate na acurácia, usa avg_execution_time como critério.
        """
        if not self.agent_history:
            return "Nenhum histórico de agentes funcionais disponível."
        
        # Filtrar agentes com performance válida
        functional_agents = [
            agent for agent in self.agent_history 
            if agent.get("performance", {}).get("accuracy", 0) > 0
        ]
        
        if not functional_agents:
            return "Nenhum agente funcional encontrado no histórico."
        
        # Ordenar por acurácia (desc) e tempo de execução (asc)
        functional_agents.sort(
            key=lambda x: (
                -x.get("performance", {}).get("accuracy", 0),
                x.get("performance", {}).get("avg_execution_time", float('inf'))
            )
        )
        
        # Top N agentes
        top_agents = functional_agents[:top_n]
        
        # Adicionar 1 agente aleatório (se houver mais)
        remaining_agents = functional_agents[top_n:]
        if remaining_agents:
            random_agent = random.choice(remaining_agents)
            top_agents.append(random_agent)
        
        # Formatar exemplos
        examples = []
        for agent in top_agents:
            # CORREÇÃO: Compatibilidade com diferentes estruturas de histórico
            # Tentar pegar thinking de diferentes locais
            thinking = (
                agent.get('thinking') or  # Estrutura antiga
                agent.get('config', {}).get('description') or  # Estrutura nova
                "Descrição não disponível"
            )
            
            example = f"""
## {agent['name']} (ID: {agent['agent_id']})
**Performance:** Acurácia: {agent['performance']['accuracy']:.1f}%, Tempo: {agent['performance']['avg_execution_time']:.2f}s
**Pensamento:** {thinking}
**Configuração:** {json.dumps(agent['config'], indent=2, ensure_ascii=False)}
"""
            examples.append(example)
        
        return "\n".join(examples)
    
    def _identify_error_type(self, agent: Dict[str, Any]) -> str:
        """Identifica tipo de erro baseado na performance do agente."""
        accuracy = agent.get("performance", {}).get("accuracy", 0)
        execution_time = agent.get("performance", {}).get("avg_execution_time", 0)
        
        if accuracy == 0:
            return "Erro crítico - nenhuma resposta correta"
        elif accuracy < 10:
            return "Erro de lógica - respostas predominantemente incorretas"
        elif execution_time > 10:
            return "Erro de performance - tempo de execução excessivo"
        elif accuracy < 30:
            return "Erro de arquitetura - baixa acurácia geral"
        else:
            return "Erro não classificado"
    
    @staticmethod
    def _detailed_results(agent: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Resultados por execução (o histórico antigo usava outra chave)."""
        return agent.get("testing_stats", {}).get("detailed_results") or agent.get("detailed_results", [])
    
    def _extract_detailed_errors(self, agent: Dict[str, Any]) -> str:
        """
        Extrai erros detalhados de um agente para incluir no prompt do meta-agente.
        
        Args:
            agent: Dicionário com dados do agente
            
        Returns:
            String formatada com erros detalhados
        """
        error_details = ""
        detailed_results = self._detailed_results(agent)
        
        if not detailed_results:
            return error_details
        
        # Coletar erros de diferentes fontes
        all_errors = []
        
        # 1. Erros gerais do run (se existir)
        for run_result in detailed_results:
            if "errors" in run_result and run_result["errors"]:
                all_errors.extend(run_result["errors"])
            
            # 2. Erros específicos de problemas
            problem_results = run_result.get("problem_results", [])
            for problem in problem_results:
                if "error" in problem and problem["error"]:
                    all_errors.append(f"Problema '{problem.get('problem', 'Unknown')}': {problem['error']}")
                
                # 3. Erros de test cases específicos
                if "details" in problem:
                    for detail in problem["details"]:
                        if "error" in detail and detail["error"]:
                            # Extrair apenas a parte mais relevante do erro
                            error_msg = detail['error']
                            if "Traceback" in error_msg:
                                # Pegar apenas a última linha do traceback
                                lines = error_msg.strip().split('\n')
                                error_msg = lines[-1] if lines else error_msg
                            all_errors.append(f"Test case: {error_msg}")
        
        # Remover duplicatas mantendo ordem
        unique_errors = []
        seen = set()
        for error in all_errors:
            if error not in seen:
                unique_errors.append(error)
                seen.add(error)
        
        # Limitar a 5 erros mais representativos
        if unique_errors:
            error_details = "\n\n**ERROS ESPECÍFICOS ENCONTRADOS:**\n"
            for i, error in enumerate(unique_errors[:5], 1):
                error_details += f"{i}. {error}\n"
            
            if len(unique_errors) > 5:
                error_details += f"... e mais {len(unique_errors) - 5} erros similares\n"
        
        return error_details

    def get_non_functional_examples(self, max_n: int = 3) -> str:
        """
        Retorna exemplos de agentes não funcionais para evitar padrões problemáticos.
        Inclui erros detalhados para melhor aprendizado do meta-agente.
        """
        if not self.agent_history:
            return "Nenhum histórico disponível."
        
        # Filtrar agentes com baixa performance (< 30% acurácia) OU com erros de execução
        non_functional_agents = []
        for agent in self.agent_history:
            accuracy = agent.get("performance", {}).get("accuracy", 0)
            detailed_results = self._detailed_results(agent)
            has_execution_error = (detailed_results and len(detailed_results) > 0 and 
                                 "raw_error_details" in detailed_results[0])
            
            if accuracy < 30 or has_execution_error:
                non_functional_agents.append(agent)
        
        if not non_functional_agents:
            return "Nenhum exemplo de baixa performance encontrado."
        
        # Pegar até max_n exemplos
        selected_agents = non_functional_agents[-max_n:]  # os mais recentes
        
        # Formatar exemplos com erros detalhados
        examples = []
        for agent in selected_agents:
            error_type = self._identify_error_type(agent)
            
            # Extrair erros detalhados usando nova função
            error_details = self._extract_detailed_errors(agent)
            
            # Verificar se há erro bruto disponível (código original)
            raw_error_details = ""
            detailed_results = self._detailed_results(agent)
            if detailed_results and len(detailed_results) > 0 and "raw_error_details" in detailed_results[0]:
                error_info = detailed_results[0]["raw_error_details"]
                raw_error_details = f"""

**CÓDIGO PROBLEMÁTICO GERADO PELO META-AGENTE:**
```python
{error_info["problematic_code"]}
```

**ERRO BRUTO QUE ACONTECEU:**
```
{error_info["error_message"]}
```"""
            
            # CORREÇÃO: Compatibilidade com diferentes estruturas de histórico
            # Tentar pegar thinking de diferentes locais
            thinking = (
                agent.get('thinking') or  # Estrutura antiga
                agent.get('config', {}).get('description') or  # Estrutura nova
                "Descrição não disponível"
            )
            
            example = f"""
## {agent['name']} (ID: {agent['agent_id']}) - PROBLEMÁTICO
**Performance:** Acurácia: {agent['performance']['accuracy']:.1f}%
**Tipo de Erro:** {error_type}{error_details}{raw_error_details}
**Problema Identificado:** {thinking}
**Configuração que NÃO funcionou:** {json.dumps(agent['config'], indent=2, ensure_ascii=False)}
"""
            examples.append(example)
        
        return "\n".join(examples)
    
    def _build_meta_prompt(self, task_explicacao: str) -> str:
        """Constrói prompt para o meta-agente."""
        arquiteturas_agentes = f"Modelos disponíveis: {', '.join(self.available_models)}"
        exemplos_funcionais = self.get_functional_examples()
        exemplos_nao_funcionais = self.get_non_functional_examples()
        
        prompt = f"""Seu objetivo é criar PIPELINES INTELIGENTES de agentes que MAXIMIZEM A ACURÁCIA e MINIMIZEM O TEMPO DE EXECUÇÃO através de colaboração, especialização e raciocínio distribuído.

Para melhorar a performance, você pode usar as seguintes técnicas:
- Usar diferentes modelos para diferentes funções
- Pipelines podem usar outputs anteriores via arquitetura_respostas_anteriores
- Pense em especialização: cada agente tem função específica
- Considere edge cases e robustez

Para minimizar o tempo de execução, você pode usar as seguintes técnicas:
- Usar modelos mais leves
- Usar pipelines mais simples
- Usar pipelines com menos agentes
- Usar pipelines com menos iterações

TÉCNICAS DISPONÍVEIS:
- Single Agent: Um agente especializado
- Sequential Pipeline: Agente1 → Agente2 → ... → AgentN  
- Debate Pipeline: Múltiplos especialistas → Decisão final
- Reflection Pipeline: Agente principal ↔ Agente revisor
- Hierarchical: Agente coordenador + agentes especializados

MODELOS DISPONÍVEIS:
{', '.join(self.available_models)}

# Histórico de Arquiteturas
{arquiteturas_agentes}

# Exemplos de ALTA Performance (FUNCIONAIS)
{exemplos_funcionais}

# Exemplos de BAIXA Performance (EVITAR)
{exemplos_nao_funcionais}

# Sua Missão
{task_explicacao}

RESPONDA EXCLUSIVAMENTE EM JSON com esta estrutura:
{{
  "name": "Nome descritivo do pipeline",
  "pensamento": "Por que esta arquitetura vai funcionar melhor...",
  "code": "Código Python executável que cria e orquestra os agentes"
}}

DIRETRIZES IMPORTANTES:
- Use diferentes modelos para diferentes funções
- Varie temperaturas: baixa (0.1-0.3) para precisão, media (0.4-0.6) para normalidade e alta (0.7-0.9) para criatividade
- Pipelines podem usar outputs anteriores via arquitetura_respostas_anteriores
- Pense em especialização: cada agente tem função específica
- Considere edge cases e robustez
- O código deve retornar um dicionário final com a resposta

IMPORTANTE: O código deve implementar uma função solve_problem(problem_data) que:
1. Recebe problem_data (dicionário do problema LeetCode)
2. Executa o pipeline de agentes
3. Retorna dicionário com a resposta final

CRIE UM PIPELINE REVOLUCIONÁRIO!"""
        
        return prompt
    
    def generate_agent_code(self, task_explicacao: str) -> Dict[str, Any]:
        """
        Gera código executável para novo(s) agente(s).
        
        Args:
            task_explicacao: Descrição da tarefa/objetivo do agente
            
        Returns:
            Dict com name, pensamento e code do agente gerado
        """
        prompt = self._build_meta_prompt(task_explicacao)
        
        example = json.dumps({
            "name": "Edge Case Aware Generator",
            "pensamento": "Pipeline em duas etapas: extrai edge cases e depois gera código robusto.",
            "code": EXAMPLE_CODE % {"model": self.available_models[0]}
        }, indent=2, ensure_ascii=False)
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT.replace("@@EXEMPLO@@", example)},
            {"role": "user", "content": prompt}
        ]
        spec = self._ask(messages)
        
        # ADAS: o meta-agente revisa a própria ideia antes do teste
        reviews = [
            "Revise sua proposta. Ela é mesmo diferente dos agentes do histórico? Se não for, proponha algo novo. "
            "Procure também erros no código.",
            "Revise mais uma vez. Confira os nomes dos parâmetros de LLM_Agent, os modelos disponíveis e se "
            "solve_problem sempre devolve {\"code\": ...}."
        ]
        for review in reviews[:self.REFLECTIONS]:
            spec = self._revise(messages, spec, review)
        return spec
    
    def _ask(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Pede uma proposta ao meta-agente. Em caso de problema, devolve {"erro": ...}."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperatura
            )
        except Exception as e:
            return {"erro": f"Falha ao chamar o modelo: {e}"}
        
        raw_response = (response.choices[0].message.content or "").split("</think>")[-1]
        start_idx, end_idx = raw_response.find('{'), raw_response.rfind('}')
        try:
            spec = json.loads(raw_response[start_idx:end_idx + 1], strict=False)
        except json.JSONDecodeError as e:
            return {"erro": f"A resposta não é JSON válido: {e}"}
        
        missing = [key for key in self.arquitetura_resposta if not isinstance(spec.get(key), str)]
        if missing:
            return {"erro": f"Campos ausentes na resposta: {missing}"}
        return spec
    
    def _revise(self, messages: List[Dict[str, str]], spec: Dict[str, Any], request: str) -> Dict[str, Any]:
        """Pede uma nova versão. Mantém a anterior se a resposta vier quebrada."""
        if "erro" in spec:
            request = f"Sua última resposta falhou: {spec['erro']}"
        revised = self._ask(messages + [
            {"role": "assistant", "content": json.dumps(spec, ensure_ascii=False)},
            {"role": "user", "content": request + "\nResponda só com o objeto JSON completo: name, pensamento e code."}
        ])
        return spec if "erro" in revised and "erro" not in spec else revised
    
    @staticmethod
    def _load_agent(agent_code: str) -> typing.Callable[[Dict[str, Any]], Dict[str, Any]]:
        """Executa o código do agente e devolve sua função solve_problem."""
        namespace = {name: getattr(typing, name) for name in ("Any", "Dict", "List", "Optional", "Tuple")}
        namespace.update(LLM_Agent=LLM_Agent, __name__="generated_agent")
        exec(agent_code, namespace)  # um só namespace: imports e funções auxiliares ficam visíveis
        if not callable(namespace.get("solve_problem")):
            raise NameError("Função solve_problem não encontrada")
        return namespace["solve_problem"]
    
    def find_agent_error(self, agent_code: str) -> Optional[str]:
        """Roda o agente em um problema e devolve o erro, ou None se ele funciona."""
        try:
            result = self._load_agent(agent_code)(public_problem(load_problems()[0]))
        except Exception as e:
            return f"{type(e).__name__}: {e}"
        if not isinstance(result, dict) or not isinstance(result.get("code"), str):
            return f"solve_problem deve devolver {{'code': str}}, mas devolveu: {str(result)[:300]}"
        return None
    
    def test_agent_pipeline(self, agent_code: str, agent_name: str, runs: int = None,
                            held_out: bool = False) -> Dict[str, Any]:
        """
        FUNÇÃO ÚNICA para testar pipelines de agentes com logs detalhados.
        
        Args:
            agent_code: Código Python do pipeline
            agent_name: Nome do agente/pipeline
            runs: Número de execuções para teste (usa DEFAULT_TEST_RUNS se None)
            held_out: Usa os problemas reservados em vez dos problemas da busca
            
        Returns:
            Dict com resultados consolidados e estatísticas
        """
        # Usar valor padrão se não especificado
        if runs is None:
            runs = self.DEFAULT_TEST_RUNS
        
        def log_step(step: str, details: str = ""):
            """Log detalhado com timestamp."""
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] 🔍 {step}")
            if details:
                print(f"    ℹ️  {details}")
        
        print("\n" + "="*80)
        log_step(f"TESTANDO PIPELINE: {agent_name}")
        print("="*80)
        
        # Carregar problemas LeetCode
        log_step("Carregando problemas LeetCode...")
        try:
            problems = load_problems(held_out)
            log_step(f"✅ {len(problems)} problemas carregados")
        except Exception as e:
            log_step(f"❌ Erro ao carregar problemas: {e}")
            return {
                "name": agent_name,
                "accuracy": 0.0,
                "avg_execution_time": 0.0,
                "error": f"Erro ao carregar problemas: {str(e)}"
            }
        
        # Executar código do agente
        log_step("Executando código do agente...")
        try:
            solve_function = self._load_agent(agent_code)
            log_step("✅ Função solve_problem carregada com sucesso")
            
        except Exception as e:
            log_step(f"❌ Erro ao executar código: {e}")
            return {
                "name": agent_name,
                "accuracy": 0.0,
                "avg_execution_time": 0.0,
                "error": f"Erro ao executar código: {str(e)}",
                "all_runs": [{
                    "raw_error_details": {
                        "error_message": str(e),
                        "problematic_code": agent_code,
                        "error_type": type(e).__name__
                    }
                }]
            }
        
        # EXECUTAR MÚLTIPLAS VEZES PARA MÉTRICAS CONFIÁVEIS
        log_step(f"🔄 INICIANDO {runs} EXECUÇÕES PARA MÉTRICAS CONFIÁVEIS...")
        
        all_runs = []
        successful_runs = 0
        
        for run_num in range(1, runs + 1):
            log_step(f"🏃 EXECUÇÃO {run_num}/{runs}")
            print("-" * 60)
            
            # Testar cada problema nesta execução
            correct_count = 0
            total_problems = len(problems)
            total_time = 0
            problem_results = []
            run_errors = []
            
            for i, problem in enumerate(problems):
                problem_name = problem.get('title', f'Problem {i+1}')
                log_step(f"  Problema {i+1}/{total_problems}: {problem_name}")
                
                start_time = time.time()
                
                try:
                    # Executar agente no problema
                    result = solve_function(public_problem(problem))
                    execution_time = time.time() - start_time
                    total_time += execution_time
                    
                    log_step(f"    ⏱️  Tempo: {execution_time:.2f}s")
                    
                    # Verificar se resultado é válido
                    if isinstance(result, dict) and 'code' in result:
                        log_step(f"    ✅ Resultado válido")
                        
                        # Testar código gerado
                        temp_agent = LLM_Agent(
                            role="Test Agent",
                            instruction="Test",
                            arquitetura_resposta={"code": "code"}
                        )
                        
                        accuracy, details = temp_agent.test_code_accuracy(
                            result['code'], 
                            problem['tests'],
                            problem['id']
                        )
                        
                        if accuracy == 100:  # Considera correto apenas se 100% dos testes passaram
                            correct_count += 1
                            log_step(f"    🎯 SUCESSO - Acurácia: {accuracy:.1f}%")
                        else:
                            log_step(f"    ❌ FALHOU - Acurácia: {accuracy:.1f}%")
                            run_errors.append(f"{agent_name}: Código falhou em {100-accuracy:.1f}% dos testes (acurácia: {accuracy:.1f}%)")
                        
                        problem_results.append({
                            "problem": problem_name,
                            "success": accuracy == 100,
                            "accuracy": accuracy,
                            "execution_time": execution_time,
                            "details": details
                        })
                        
                    else:
                        log_step(f"    ❌ Resultado inválido: {type(result)}")
                        run_errors.append(f"{agent_name}: Resultado inválido - retornou {type(result)} ao invés de dict com 'code'")
                        problem_results.append({
                            "problem": problem_name,
                            "success": False,
                            "accuracy": 0,
                            "execution_time": execution_time,
                            "error": "Resultado inválido"
                        })
                        
                except Exception as e:
                    execution_time = time.time() - start_time
                    total_time += execution_time
                    error_msg = str(e)
                    log_step(f"    💥 ERRO: {error_msg}")
                    run_errors.append(f"{agent_name}: {error_msg}")
                    problem_results.append({
                        "problem": problem_name,
                        "success": False,
                        "accuracy": 0,
                        "execution_time": execution_time,
                        "error": error_msg
                    })
            
            # Calcular métricas desta execução
            run_accuracy = (correct_count / total_problems) * 100 if total_problems > 0 else 0
            run_avg_time = total_time / total_problems if total_problems > 0 else 0
            
            run_result = {
                "run_number": run_num,
                "accuracy": run_accuracy,
                "avg_execution_time": run_avg_time,
                "total_time": total_time,
                "correct_count": correct_count,
                "total_problems": total_problems,
                "problem_results": problem_results,
                "errors": run_errors
            }
            
            all_runs.append(run_result)
            
            if len(run_errors) == 0:  # Execução sem erros
                successful_runs += 1
            
            print("-" * 60)
            log_step(f"  📊 Run {run_num}: {run_accuracy:.1f}% acurácia, {run_avg_time:.2f}s tempo médio")
            
            if run_errors:
                log_step(f"  ⚠️  {len(run_errors)} erros nesta execução")
        
        # CALCULAR ESTATÍSTICAS CONSOLIDADAS
        log_step("📈 CALCULANDO ESTATÍSTICAS CONSOLIDADAS...")
        
        if not all_runs:
            log_step("❌ Nenhuma execução válida")
            return {
                "name": agent_name,
                "accuracy": 0.0,
                "avg_execution_time": 0.0,
                "error": "Nenhuma execução válida"
            }
        
        # Métricas médias
        accuracies = [run['accuracy'] for run in all_runs]
        avg_times = [run['avg_execution_time'] for run in all_runs]
        
        final_accuracy = sum(accuracies) / len(accuracies)
        final_avg_time = sum(avg_times) / len(avg_times)
        
        # Estatísticas adicionais
        accuracy_std = (sum([(acc - final_accuracy)**2 for acc in accuracies]) / len(accuracies)) ** 0.5
        time_std = (sum([(t - final_avg_time)**2 for t in avg_times]) / len(avg_times)) ** 0.5
        
        min_accuracy = min(accuracies)
        max_accuracy = max(accuracies)
        min_time = min(avg_times)
        max_time = max(avg_times)
        
        # Logs das estatísticas finais
        log_step("🎯 RESULTADOS FINAIS CONSOLIDADOS:")
        log_step(f"  📊 Acurácia Média: {final_accuracy:.1f}% (±{accuracy_std:.1f})")
        log_step(f"  📊 Acurácia Range: {min_accuracy:.1f}% - {max_accuracy:.1f}%")
        log_step(f"  ⏱️  Tempo Médio: {final_avg_time:.2f}s (±{time_std:.2f})")
        log_step(f"  ⏱️  Tempo Range: {min_time:.2f}s - {max_time:.2f}s")
        log_step(f"  ✅ Execuções Bem-sucedidas: {successful_runs}/{runs}")
        
        return {
            "name": agent_name,
            "accuracy": final_accuracy,
            "accuracy_std": accuracy_std,
            "accuracy_range": [min_accuracy, max_accuracy],
            "avg_execution_time": final_avg_time,
            "time_std": time_std,
            "time_range": [min_time, max_time],
            "successful_runs": successful_runs,
            "total_runs": runs,
            "all_runs": all_runs
        }
    
    def create_and_evaluate_agent(self, task_explicacao: str, runs: int = None) -> Dict[str, Any]:
        """
        Fluxo completo: gera agente → testa → salva no histórico.
        
        Args:
            task_explicacao: Descrição da tarefa para o novo agente
            
        Returns:
            Dict com informações completas do agente criado e testado
        """
        print("🤖 Gerando novo agente...")
        
        # Gerar código do agente
        agent_spec = self.generate_agent_code(task_explicacao)
        
        # ADAS: se o agente dá erro, o meta-agente recebe a mensagem e corrige
        for attempt in range(self.MAX_REPAIRS + 1):
            error = agent_spec.get("erro") or self.find_agent_error(agent_spec["code"])
            if error is None or attempt == self.MAX_REPAIRS:
                break
            print(f"🔧 Correção {attempt + 1}/{self.MAX_REPAIRS}: {error[:150]}")
            agent_spec = self._revise(
                [{"role": "system", "content": self.SYSTEM_PROMPT.replace("@@EXEMPLO@@", "")},
                 {"role": "user", "content": task_explicacao}],
                agent_spec,
                f"O código falhou com este erro:\n{error}\nCorrija o código."
            )
        
        if "erro" in agent_spec:
            return {
                "success": False,
                "error": "Erro na geração do agente",
                "details": agent_spec
            }
        
        print(f"✅ Agente gerado: {agent_spec['name']}")
        print(f"💭 Pensamento: {agent_spec['pensamento']}")
        
        # Testar agente usando função centralizada
        print("🧪 Testando agente...")
        test_results = self.test_agent_pipeline(
            agent_code=agent_spec['code'],
            agent_name=agent_spec['name'],
            runs=runs
        )
        
        # Adicionar ao histórico usando função centralizada
        agent_entry = self.add_agent_to_history(
            agent_name=agent_spec['name'],
            agent_code=agent_spec['code'],
            description=agent_spec['pensamento'],
            test_results=test_results,
            agent_type="generated_pipeline"
        )
        
        print(f"📊 Performance: {test_results['accuracy']:.1f}% acurácia, {test_results['avg_execution_time']:.2f}s tempo médio")
        
        return {
            "success": True,
            "agent": agent_entry,
            "performance": test_results
        }
    
    def get_agent_statistics(self) -> Dict[str, Any]:
        """Retorna estatísticas do histórico de agentes."""
        if not self.agent_history:
            return {"total_agents": 0}
        
        accuracies = [agent.get("performance", {}).get("accuracy", 0) for agent in self.agent_history]
        execution_times = [agent.get("performance", {}).get("avg_execution_time", 0) for agent in self.agent_history]
        
        return {
            "total_agents": len(self.agent_history),
            "avg_accuracy": sum(accuracies) / len(accuracies),
            "max_accuracy": max(accuracies),
            "min_accuracy": min(accuracies),
            "avg_execution_time": sum(execution_times) / len(execution_times),
            "functional_agents": len([a for a in self.agent_history if a.get("performance", {}).get("accuracy", 0) >= 30]),
            "high_performance_agents": len([a for a in self.agent_history if a.get("performance", {}).get("accuracy", 0) >= 70])
        }
    
    def list_top_agents(self, top_n: int = 5) -> List[Dict[str, Any]]:
        """Lista os top N agentes por performance."""
        if not self.agent_history:
            return []
        
        sorted_agents = sorted(
            self.agent_history,
            key=lambda x: (
                -x.get("performance", {}).get("accuracy", 0),
                x.get("performance", {}).get("avg_execution_time", float('inf'))
            )
        )
        
        return sorted_agents[:top_n]
    
    def add_agent_to_history(self, 
                           agent_name: str,
                           agent_code: str, 
                           description: str,
                           test_results: Dict[str, Any],
                           agent_type: str = "pipeline") -> Dict[str, Any]:
        """
        Adiciona agente testado ao histórico de forma padronizada.
        
        Args:
            agent_name: Nome do agente
            agent_code: Código do agente
            description: Descrição do agente
            test_results: Resultados do test_agent_pipeline()
            agent_type: Tipo do agente (pipeline, manual_pipeline, etc.)
            
        Returns:
            Dict com entrada do histórico criada
        """
        agent_entry = {
            "agent_id": self._generate_agent_id(),
            "name": agent_name,
            "creation_timestamp": datetime.now().isoformat(),
            "config": {
                "type": agent_type,
                "code": agent_code,
                "description": description
            },
            "performance": {
                "accuracy": test_results.get('accuracy', 0.0),
                "accuracy_std": test_results.get('accuracy_std', 0.0),
                "accuracy_range": test_results.get('accuracy_range', [0.0, 0.0]),
                "avg_execution_time": test_results.get('avg_execution_time', 0.0),
                "time_std": test_results.get('time_std', 0.0),
                "time_range": test_results.get('time_range', [0.0, 0.0])
            },
            "testing_stats": {
                "successful_runs": test_results.get('successful_runs', 0),
                "total_runs": test_results.get('total_runs', 0),
                "detailed_results": test_results.get('all_runs', [])
            }
        }
        
        # Adicionar ao histórico
        self.agent_history.append(agent_entry)
        self._save_history()
        
        print(f"💾 Agente {agent_name} salvo no histórico com ID: {agent_entry['agent_id']}")
        
        return agent_entry


# Exemplo de uso
if __name__ == "__main__":
    # Criar meta-agente
    meta_agent = LLM_Meta_Agent(model="ollama:qwen3:32b", temperatura=0.3)
    
    # Exemplo de criação de agente
    task = """
    Criar um agente/pipeline que maximize a acurácia em problemas de algoritmos LeetCode.
    O agente deve ser capaz de resolver problemas de diferentes categorias como:
    - Problemas de arrays e listas
    - Problemas de strings e manipulação de texto  
    - Problemas de matemática e lógica
    - Problemas de estruturas de dados básicas
    
    Foque em crear uma solução robusta que combine diferentes técnicas de raciocínio.
    """
    
    print("🚀 Iniciando criação de novo agente...")
    result = meta_agent.create_and_evaluate_agent(task)
    
    if result["success"]:
        print("\n✅ Agente criado e testado com sucesso!")
        print(f"📊 Estatísticas: {meta_agent.get_agent_statistics()}")
    else:
        print(f"\n❌ Erro: {result['error']}") 