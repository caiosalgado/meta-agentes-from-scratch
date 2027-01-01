# %%
import json
import aisuite as ai
from typing import Dict, List, Any, Optional, Tuple
import re

from code_runner import run_tests


def public_problem(problem_data: Dict[str, Any]) -> Dict[str, Any]:
    """Cópia do problema sem o último teste, que fica escondido dos agentes."""
    return {**problem_data, "tests": problem_data["tests"][:-1]}


class LLM_Agent:
    def __init__(
        self,
        role: str,
        instruction: str,
        arquitetura_resposta: Dict[str, str],
        temperatura: float = 0.7,
        arquitetura_respostas_anteriores: Optional[List[Dict[str, str]]] = None,
        model: str = "ollama:qwen3:4b"
    ):
        """
        Inicializa um agente LLM para resolver problemas.
        
        Args:
            role: O papel/função do agente (ex: "Especialista em Python")
            instruction: Instruções específicas para o agente
            arquitetura_resposta: Estrutura JSON esperada na resposta
            temperatura: Temperatura para o modelo (0.0 a 1.0)
            arquitetura_respostas_anteriores: Lista de dicionários com respostas anteriores
            model: Modelo LLM a ser usado (default: "ollama:qwen3:4b")
        """
        self.role = role
        self.instruction = instruction
        self.arquitetura_resposta = arquitetura_resposta
        self.temperatura = temperatura
        self.arquitetura_respostas_anteriores = arquitetura_respostas_anteriores or []
        
        # Configurar cliente AI
        self.client = ai.Client()
        self.client.configure({
            "ollama": {
                "timeout": 600,
            }
        })
        self.model = model
    
    def create_prompt(self, task: str) -> tuple[str, str]:
        """
        Cria system_prompt e user_prompt separados.
        
        Args:
            task: Descrição da tarefa a ser resolvida
            
        Returns:
            tuple[str, str]: (system_prompt, user_prompt)
        """
        # Processar info_section se houver respostas anteriores
        info_section = ""
        if self.arquitetura_respostas_anteriores:
            for idx, resposta in enumerate(self.arquitetura_respostas_anteriores):
                agent_id = f"{idx:02d}"
                for key, value in resposta.items():
                    info_section += f"## {key.title()} do Agente {agent_id}:\n{value}\n\n"
        
        system_prompt = (
            "Você é um {role}.\n\n"
            "Responda exatamente no formato JSON abaixo:\n"
            "{json_string}\n"
            "NAO ESQUEÇA NENHUM CAMPO!\n\n"
        ).format(
            role=self.role,
            json_string=json.dumps(self.arquitetura_resposta, indent=2, ensure_ascii=False)
        )
#         system_prompt = ("""
# Você é um {role}.

# **FORMATO OBRIGATÓRIO DA RESPOSTA**
# - Responda **somente** com um objeto JSON válido (sem markdown, sem comentários, sem texto fora das chaves).
# - O objeto deve conter **exatamente** as chaves listadas abaixo, nesta ordem:

# {json_string}

# **REGRAS PARA O CAMPO "code"**
# 1. O script deve compilar em Python 3.11 sem dependências externas.
# 2. Inclua todos os imports necessários (ex.: `from typing import List, Dict`).
# 3. Defina a função **`solve_problem(problem_data)`** que retorna um dicionário **`{"code": "...python..."}`**.
# 4. Para qualquer string multi-linha dentro do código (prompts, f-strings, etc.) escolha *uma* das duas opções:
#    • Use aspas triplas:  
#      ```python
#      instruction = f'''Implemente solução:
# Análise: {{analysis["analysis"]}}

# Requisitos: código limpo
# '''
#      ```
#    • Ou mantenha tudo em uma linha usando `\\n`:  
#      ```python
#      instruction = (
#          f"Implemente solução:\\n"
#          f"Análise: {{analysis['analysis']}}\\n"
#          "Requisitos: código limpo"
#      )
#      ```
#    **Nunca** quebre a linha logo após abrir `"` em f-strings.
# 5. Não inclua blocos markdown (```python) ou texto fora do JSON.
# 6. Escape `\\`, `"` e quebras de linha (`\\n`) para manter o JSON válido.

# **EXEMPLO MÍNIMO VÁLIDO**

# {
#   "name": "Simple Example",
#   "pensamento": "Demonstra formato correto.",
#   "code": "print(\\\"hello\\\")\\n"
# }
# """).format(
#     role=self.role,
#     json_string=json.dumps(self.arquitetura_resposta, indent=2, ensure_ascii=False)
# )
        
        user_prompt = (
            "# Sua Tarefa\n"
            "{task}\n\n"
            "{info_section}"
            "# Instrução\n"
            "{instruction}\n"
        ).format(
            task=task,
            info_section=info_section,
            instruction=self.instruction
        )
        
        return system_prompt, user_prompt
    
    def generate_response(self, task: str) -> Dict[str, Any]:
        """
        Gera uma resposta usando o agente configurado.
        
        Args:
            task: Descrição da tarefa a ser resolvida
            
        Returns:
            Dict[str, Any]: Resposta parseada como dicionário ou dicionário com erro
        """
        system_prompt, user_prompt = self.create_prompt(task)
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperatura
        )
        
        # Aplicar parse JSON automaticamente
        raw_response = response.choices[0].message.content
        return self.parse_json_response(raw_response)
    
    def parse_json_response(self, response: str) -> Dict[str, Any]:
        """
        Faz o parse da resposta JSON com tratamento de erros.
        
        Args:
            response: String de resposta do modelo
            
        Returns:
            Dict[str, Any]: Dicionário com a resposta parseada ou erro
        """
        # Modelos com raciocínio podem devolver o bloco <think> junto
        response = (response or "").split("</think>")[-1]
        start_idx, end_idx = response.find('{'), response.rfind('}')
        if start_idx == -1 or end_idx == -1:
            return {"erro": "JSON não encontrado na resposta"}
        try:
            # strict=False aceita quebras de linha reais dentro das strings, comuns em código
            parsed = json.loads(response[start_idx:end_idx + 1], strict=False)
        except json.JSONDecodeError as e:
            return {"erro": f"Erro ao fazer parse do JSON: {str(e)}"}
        return parsed if isinstance(parsed, dict) else {"erro": "A resposta não é um objeto JSON"}
    
    def test_code_accuracy(self, code: str, test_cases: List[Dict[str, Any]], function_name: str) -> Tuple[float, List[Dict[str, Any]]]:
        """
        Testa o código gerado contra casos de teste, em um processo separado.
        
        Args:
            code: Código Python para testar
            test_cases: Lista no formato {"input": [args...], "expected": result}
            function_name: Função que o problema pede (o "id" do problema)
            
        Returns:
            Tuple[float, List[Dict[str, Any]]]: (porcentagem_acurácia, resultados_detalhados)
        """
        if not isinstance(code, str) or not code.strip():
            return 0.0, [{"correct": False, "error": "O campo 'code' não contém código"}]
        
        # Remover cercas de markdown
        fence = re.search(r'```(?:python)?\s*\n(.*?)```', code, re.DOTALL)
        if fence:
            code = fence.group(1)
        
        results = [
            {
                'test_case': outcome['test_index'] + 1,
                'input': outcome['input'],
                'expected': outcome['expected'],
                'actual': outcome['actual'],
                'correct': outcome['passed'],
                'error': outcome.get('error_message')
            }
            for outcome in run_tests(code, function_name, test_cases, timeout_seconds=10)
        ]
        accuracy = sum(r['correct'] for r in results) / len(results) * 100 if results else 0.0
        return accuracy, results
    
    def evaluate_response(self, response: Dict[str, Any], test_cases: Optional[List[Dict[str, Any]]] = None, function_name: str = "") -> Dict[str, Any]:
        """
        Avalia a resposta do agente comparando valores esperados vs atuais.
        
        Args:
            response: Resposta do modelo já parseada como dicionário
            test_cases: Casos de teste opcionais para avaliar código
            
        Returns:
            Dict[str, Any]: Avaliação completa com feedback detalhado
        """
        evaluation = {
            'response_valid': True,
            'json_parse_successful': True,
            'parsed_response': {},
            'code_accuracy': None,
            'test_results': [],
            'feedback': []
        }
        
        # A resposta já vem parseada do generate_response
        parsed_response = response
        evaluation['parsed_response'] = parsed_response
        
        if 'erro' in parsed_response:
            evaluation['response_valid'] = False
            evaluation['json_parse_successful'] = False
            evaluation['feedback'].append(f"Erro no parse JSON: {parsed_response['erro']}")
        else:
            evaluation['feedback'].append("Resposta JSON válida")
            
            # Verificar se todos os campos obrigatórios estão presentes
            missing_fields = []
            for field in self.arquitetura_resposta.keys():
                if field not in parsed_response:
                    missing_fields.append(field)
            
            if missing_fields:
                evaluation['response_valid'] = False
                evaluation['feedback'].append(f"Campos obrigatórios ausentes: {missing_fields}")
            else:
                evaluation['feedback'].append("Todos os campos obrigatórios presentes")
            
            # Testar código se casos de teste foram fornecidos e há campo 'code'
            if test_cases and 'code' in parsed_response:
                try:
                    accuracy, test_results = self.test_code_accuracy(
                        parsed_response['code'], 
                        test_cases,
                        function_name
                    )
                    evaluation['code_accuracy'] = accuracy
                    evaluation['test_results'] = test_results
                    evaluation['feedback'].append(f"Acurácia do código: {accuracy:.1f}%")
                except Exception as e:
                    evaluation['feedback'].append(f"Erro ao testar código: {str(e)}")
        
        return evaluation
    
    def load_leetcode_problem(self, problem_data: Dict[str, Any]) -> str:
        """
        Converte dados do problema LeetCode para string de tarefa.
        
        Args:
            problem_data: Dados do problema do JSON
            
        Returns:
            str: String formatada da tarefa
        """
        return json.dumps(public_problem(problem_data), indent=2, ensure_ascii=False)
    
    def run_leetcode_test(self, problem_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executa teste completo de um problema LeetCode.
        
        Args:
            problem_data: Dados completos do problema
            
        Returns:
            Dict[str, Any]: Resultado da avaliação
        """
        # Gerar resposta para o problema (já retorna dicionário parseado)
        task_str = self.load_leetcode_problem(problem_data)
        response = self.generate_response(task_str)
        
        # Avaliar resposta com casos de teste
        test_cases = problem_data.get('tests', [])
        evaluation = self.evaluate_response(response, test_cases, problem_data['id'])
        
        return {
            'problem_id': problem_data.get('id'),
            'problem_title': problem_data.get('title'),
            'response': response,
            'evaluation': evaluation
        }



# %%

if __name__ == "__main__":
    # Carrega o JSON completo (só quando executar diretamente)
    with open("leetcode_problems.json", encoding="utf-8") as f:
        problems = json.load(f)["problems"]

    # Todo o código de exemplo que estava solto:
    agente = LLM_Agent(
        role="Especialista em Algoritmos Python",
        instruction="Implemente uma solução eficiente para o problema. Use apenas funções standalone (não classes).",
        arquitetura_resposta={
            "analysis": "Análise detalhada do problema",
            "explanation": "Explicação da solução step-by-step", 
            "code": "Código Python completo - apenas função standalone",
            "complexity": "Análise de complexidade temporal e espacial"
        },
        temperatura=0.3,
        model="ollama:gemma3:4b"
    )

    # Resto do código de teste...
    # %%
    # Criar agente para resolver problemas de algoritmos
    agente = LLM_Agent(
        role="Especialista em Algoritmos Python",
        instruction="Implemente uma solução eficiente para o problema. Use apenas funções standalone (não classes).",
        arquitetura_resposta={
            "analysis": "Análise detalhada do problema",
            "explanation": "Explicação da solução step-by-step",
            "code": "Código Python completo - apenas função standalone",
            "complexity": "Análise de complexidade temporal e espacial"
        },
        temperatura=0.3,
        # model="ollama:qwen3:4b"
        model="ollama:gemma3:4b"
    )

    # Testar o agente com o novo formato
    print("=== TESTANDO PROBLEMA: isPalindrome ===")
    palindrome_problem = problems[0]

    # %%
    result = agente.run_leetcode_test(palindrome_problem)

    print(f"\nProblema: {result['problem_title']} ({result['problem_id']})")
    accuracy = result['evaluation']['code_accuracy'] or 0
    print(f"Acurácia: {accuracy:.1f}%")
    print(f"Feedback: {result['evaluation']['feedback']}")

    print("\n=== RESPOSTA COMPLETA ===")
    print(json.dumps(result['response'], indent=2, ensure_ascii=False))

    print("\n=== RESULTADOS DOS TESTES ===")
    for test_result in result['evaluation']['test_results']:
        status = "✅" if test_result['correct'] else "❌"
        print(f"{status} Teste {test_result['test_case']}: input={test_result['input']}, expected={test_result['expected']}, actual={test_result['actual']}")
        if test_result['error']:
            print(f"   Erro: {test_result['error']}")

    # %%
    # Testar todos os problemas
    print("\n" + "="*50)
    print("TESTANDO TODOS OS PROBLEMAS")
    print("="*50)

    all_results = []
    for problem in problems:
        print(f"\n--- {problem['title']} ---")
        result = agente.run_leetcode_test(problem)
        all_results.append(result)
        
        accuracy = result['evaluation']['code_accuracy'] or 0
        print(f"Acurácia: {accuracy:.1f}%")
        correct_count = sum(1 for test in result['evaluation']['test_results'] if test['correct'])
        total_count = len(result['evaluation']['test_results'])
        print(f"Testes corretos: {correct_count}/{total_count}")

    # Resumo final
    print(f"\n{'='*50}")
    print("RESUMO FINAL")
    print(f"{'='*50}")
    total_accuracy = sum(r['evaluation']['code_accuracy'] or 0 for r in all_results) / len(all_results)
    print(f"Acurácia média: {total_accuracy:.1f}%")

    for result in all_results:
        accuracy = result['evaluation']['code_accuracy'] or 0
        status = "🎯" if accuracy >= 80 else "⚠️" if accuracy >= 50 else "❌"
        print(f"{status} {result['problem_title']}: {accuracy:.1f}%")
