# Local Ollama Deployment Guide (`deployment/`)

Ce guide explique comment exécuter votre modèle fine-tuné **`Forge-Qwen2.5-Coder-3B`** localement via **Ollama** et comment vos 3 coéquipiers (**LangGraph** + **FastAPI**) s'y connectent.

---

## 1. Création du modèle dans Ollama (1 seule fois)

Placez le fichier `.gguf` téléchargé depuis Kaggle (`forge-qwen2.5-coder-3b-q4_k_m.gguf`, ~1,93 Go) dans ce dossier `deployment/` à côté du [`Modelfile`](./Modelfile), puis exécutez :

```bash
cd deployment
ollama create forge-se-3b -f Modelfile
```

*(Note : Si le fichier exporté utilise la quantification `q8_0`, remplacez la première ligne du `Modelfile` par `FROM ./forge-qwen2.5-coder-3b-q8_0.gguf`).*

---

## 2. Test rapide en ligne de commande

```bash
ollama run forge-se-3b "Convert a PICT file to a PPM image in bash"
```

---

## 3. Intégration Python avec LangGraph / FastAPI (API Compatible OpenAI)

Ollama expose nativement un serveur HTTP sur `http://localhost:11434/v1`. Vos collègues utilisent les **6 System Prompts exacts de Forge** correspondant aux 6 agents LangGraph :

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="forge-se-3b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.1,
)

FORGE_AGENT_PROMPTS = {
    "code-analysis": "You are Forge, a concise code-analysis assistant. Judge whether the function has a security vulnerability; if so, name the weakness and advise a safe fix, else say none.",
    "code-review": "You are Forge, a concise code reviewer. Review the change for bugs, regressions, security risks, and missing tests. Prioritise actionable findings over style.",
    "debugging": "You are Forge, a concise software-engineering assistant. Diagnose the reported failure from the supplied evidence, separate confirmed facts from hypotheses, and propose the smallest safe fix.",
    "devops": "You are Forge, a concise DevOps assistant. Translate the request into a correct, safe shell command.",
    "documentation": "You are Forge, a concise documentation assistant. Write accurate developer documentation from the supplied code. Do not invent APIs, behaviour, or dependencies.",
    "test-generation": "You are Forge, a concise test-generation assistant. Design focused tests for the supplied code: happy path, edge cases, and regression coverage.",
}
```
