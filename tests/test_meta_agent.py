"""Testes sem modelo: testador de código, separação dos problemas e ciclo de busca."""

import json
import re

import pytest

import llm_meta_agent
from llm_agent import LLM_Agent, public_problem
from llm_meta_agent import EXAMPLE_CODE, HELD_OUT_PROBLEMS, LLM_Meta_Agent, load_problems

PROBLEMS = {p["id"]: p for p in load_problems() + load_problems(held_out=True)}
GOOD = """
import json
HELPER = {"isPalindrome": "def isPalindrome(x): return str(x) == str(x)[::-1]"}
def pick(problem_id):
    return json.loads(json.dumps(HELPER.get(problem_id, "def nothing(): pass")))
def solve_problem(problem_data):
    return {"code": pick(problem_data["id"])}
"""
MERGE = """
class ListNode:
    def __init__(self, val=0, next=None):
        self.val, self.next = val, next

def mergeKLists(lists: List[Optional[ListNode]]) -> Optional[ListNode]:
    values = []
    for node in lists:
        while node:
            values.append(node.val)
            node = node.next
    head = None
    for value in sorted(values, reverse=True):
        head = ListNode(value, head)
    return head
"""


@pytest.fixture
def agent():
    return LLM_Agent("role", "instruction", {"code": "string"})


@pytest.fixture
def meta(tmp_path):
    return LLM_Meta_Agent(model="fake", history_file=str(tmp_path / "history.json"), agent_models=["ollama:fake"])


def accuracy(agent, code, problem_id):
    return agent.test_code_accuracy(code, PROBLEMS[problem_id]["tests"], problem_id)[0]


def test_typing_names_and_classes_do_not_break_the_runner(agent):
    two_sum = ("def twoSum(nums: List[int], target: int) -> List[int]:\n"
               "    return next([i, j] for i in range(len(nums)) for j in range(i + 1, len(nums))\n"
               "                if nums[i] + nums[j] == target)")
    assert accuracy(agent, two_sum, "twoSum") == 100
    assert accuracy(agent, f"```python\n{two_sum}\n```", "twoSum") == 100
    assert accuracy(agent, MERGE, "mergeKLists") == 100


def test_wrong_or_missing_code_fails(agent):
    assert accuracy(agent, "def twoSum(nums, target): return [0, 0]", "twoSum") == 0
    assert accuracy(agent, None, "twoSum") == 0


def test_json_with_real_newlines(agent):
    assert agent.parse_json_response('<think>{x}</think>{"code": "a\nb"}') == {"code": "a\nb"}
    assert "erro" in agent.parse_json_response("nada")


def test_hidden_test_is_removed():
    problem = PROBLEMS["twoSum"]
    assert public_problem(problem)["tests"] == problem["tests"][:-1]
    assert len(problem["tests"]) == 3  # o original não muda


def test_held_out_problems_are_not_in_the_search():
    assert {p["id"] for p in load_problems(held_out=True)} == set(HELD_OUT_PROBLEMS)
    assert not {p["id"] for p in load_problems()} & set(HELD_OUT_PROBLEMS)


def test_agents_never_receive_the_hidden_test(meta, monkeypatch):
    seen = []
    monkeypatch.setattr(meta, "_load_agent", lambda code: lambda p: seen.append(p) or {"code": "x = 1"})
    meta.test_agent_pipeline("", "spy", runs=1)
    assert seen and all(len(p["tests"]) == len(PROBLEMS[p["id"]]["tests"]) - 1 for p in seen)


def test_prompt_example_is_valid(meta, monkeypatch):
    sent = []
    monkeypatch.setattr(meta, "_ask", lambda messages: sent.append(messages) or {"name": "n", "pensamento": "p", "code": "c"})
    meta.generate_agent_code("task")
    assert len(sent) == 1 + meta.REFLECTIONS
    system = sent[0][0]["content"]
    example = json.loads(re.search(r'\{\n  "name": "Edge Case.*?\n\}', system, re.DOTALL).group())
    compile(example["code"], "example", "exec")
    assert "@@EXEMPLO@@" not in system


def test_imports_and_helpers_are_visible(meta):
    assert meta.find_agent_error(GOOD) is None
    result = meta.test_agent_pipeline(GOOD, "good", runs=1)
    assert result["accuracy"] == pytest.approx(100 / len(load_problems()))


def test_broken_agent_is_repaired_with_its_error(meta, monkeypatch):
    answers = [{"name": "a", "pensamento": "p", "code": "def solve_problem(p): return undefined_name"}] * 3
    answers.append({"name": "a", "pensamento": "p", "code": GOOD})
    sent = []
    monkeypatch.setattr(meta, "_ask", lambda messages: sent.append(messages) or answers[len(sent) - 1])
    result = meta.create_and_evaluate_agent("task", runs=1)
    assert result["success"] and len(sent) == 4
    assert "undefined_name" in sent[-1][-1]["content"]


def test_errors_reach_the_next_prompt(meta):
    result = meta.test_agent_pipeline("def solve_problem(p): raise ValueError('boom')", "bad", runs=1)
    meta.add_agent_to_history("bad", "code", "description", result)
    broken = meta.test_agent_pipeline("def solve_problem(", "syntax", runs=1)
    meta.add_agent_to_history("syntax", "def solve_problem(", "description", broken)
    prompt = meta._build_meta_prompt("task")
    assert "boom" in prompt and "ERRO BRUTO" in prompt


def test_model_failure_is_reported(meta, monkeypatch):
    monkeypatch.setattr(meta, "_ask", lambda messages: {"erro": "offline"})
    result = meta.create_and_evaluate_agent("task", runs=1)
    assert not result["success"] and result["details"]["erro"] == "offline"
