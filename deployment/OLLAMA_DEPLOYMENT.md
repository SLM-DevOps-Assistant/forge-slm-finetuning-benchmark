# Local Ollama & Hugging Face Hub Deployment Guide (`deployment/`)

Ce guide couvre la validation locale de votre modèle fine-tuné **`forge-qwen2.5-coder-3b-q8_0.gguf`** (`3,06 Go`, quantification `Q8_0` 8-bit quasi sans perte issue du meilleur checkpoint `Step 200`, `Eval Loss = 0.9759`), sa publication sur **Hugging Face Hub**, et son intégration dans **LangGraph / FastAPI**.

---

## 1. Validation Locale Rapide avec Ollama (`smoke test` — 60 secondes)

Depuis la racine du dépôt :

```powershell
# 1. Enregistrer le modèle fine-tuné dans votre instance Ollama locale
Push-Location deployment
ollama create forge-se-3b -f Modelfile
Pop-Location

# 2. Exécuter le smoke test automatisé sur les 6 rôles d'agents Forge
python scripts/smoke_test_ollama.py --model forge-se-3b
```

Vous pouvez aussi discuter interactivement avec le modèle :
```powershell
ollama run forge-se-3b "Translate into a safe bash command: list all listening TCP ports with process names"
```

---

## 2. Publication sur Hugging Face Hub (Partage instantané avec l'équipe)

Une fois le smoke test local validé, publiez l'adaptateur PEFT LoRA (`114 Mo`) et le modèle GGUF (`3,06 Go`) sur Hugging Face Hub :

```powershell
# Connexion (avec un token Hugging Face ayant la permission 'Write')
huggingface-cli login

# Publication de l'adaptateur LoRA + GGUF + Model Card officielle
python scripts/publish_to_huggingface.py --repo-id <VOTRE_ORG_OU_USER>/forge-qwen2.5-coder-3b
```

> **Avantage majeur pour vos 3 coéquipiers (LangGraph / FastAPI)** : Dès que le fichier `.gguf` est sur Hugging Face Hub, vos collègues peuvent le lancer directement dans Ollama **en une seule commande sans téléchargement manuel** :
> ```bash
> ollama run hf.co/<VOTRE_ORG_OU_USER>/forge-qwen2.5-coder-3b:Q8_0
> ```

---

## 3. Intégration Python avec LangGraph & FastAPI (API Compatible OpenAI)

Ollama sert automatiquement une API REST compatible OpenAI sur `http://localhost:11434/v1` :

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="forge-se-3b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.1,
)

# Prompts système officiels appris durant le Fine-Tuning QLoRA (Forge v3)
FORGE_AGENT_PROMPTS = {
    "code-analysis": "You are Forge, a concise code-analysis assistant. Judge whether the function has a security vulnerability; if so, name the weakness and advise a safe fix, else say none.",
    "code-review": "You are Forge, a concise code reviewer. Review the change for bugs, regressions, security risks, and missing tests. Prioritise actionable findings over style.",
    "debugging": "You are Forge, a concise software-engineering assistant. Diagnose the reported failure from the supplied evidence, separate confirmed facts from hypotheses, and propose the smallest safe fix.",
    "devops": "You are Forge, a concise DevOps assistant. Translate the request into a correct, safe shell command.",
    "documentation": "You are Forge, a concise documentation assistant. Write accurate developer documentation from the supplied code. Do not invent APIs, behaviour, or dependencies.",
    "test-generation": "You are Forge, a concise test-generation assistant. Design focused tests for the supplied code: happy path, edge cases, and regression coverage.",
}
```
