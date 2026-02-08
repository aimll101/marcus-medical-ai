# Marcus MDT Medical AI

Multi-Disciplinary Team (MDT) consultation system for medical question answering using multi-agent consensus with RAG-enhanced knowledge retrieval.

## Overview

This system simulates a medical MDT consultation where multiple AI specialists collaborate to answer medical questions. The MDT Leader dynamically selects appropriate specialists based on the question domain, and each specialist retrieves relevant knowledge from a Qdrant vector database.

### Key Features

- **Dynamic Specialist Selection**: MDT Leader analyzes questions and recruits 3-5 relevant specialists from 14 available roles
- **Multi-Model Diversity**: Each specialist uses a different LLM via OpenRouter for diverse perspectives
- **RAG-Enhanced Agents**: Each agent retrieves role-specific knowledge from Qdrant vector database
- **ICC Consensus**: Intraclass Correlation Coefficient measures inter-rater agreement
- **Early Termination**: Stops when ICC >= 0.75 (excellent consensus)
- **Usage Tracking**: Token counts, costs, and latency tracking per model/role
- **CSV Export**: Results exported to both JSON and CSV formats

## Step-by-Step Setup Guide

### Step 1: Clone Code

```bash
# Clone the repository
git clone https://github.com/aimll101/marcus-medical-ai.git

cd marcus-medical-ai
```

### Step 2: Install UV Environment

```bash
# Set up the UV environment following the installation procedure in the link below
https://github.com/datawhalechina/all-in-rag/blob/main/docs/chapter1/virtualenv.md

# Create virtual environment
python3 -m venv venv
source ./.venv/bin/activate   

# Install dependencies
uv pip install -r requirements.txt
```

### Step 3: Configure Environment Variables

Edit `.env` file:
```bash
# Configure the OpenRouter API platform key
OPENROUTER_API_KEY=sk-or-v1-your-api-key-here
```

### Step 4: Prepare Medical Datasets
```bash
# Dataset Download Link
通过网盘分享的文件：data
链接: https://pan.baidu.com/s/1DBChr3w8vX5wIs1yUb9FUA?pwd=pnga 提取码: pnga 
--来自百度网盘超级会员v7的分享
```
Place your validation datasets in `data/validation/`:

```
data/validation/
├── medqa/
│   └── US/
│       └── test.jsonl       # MedQA USMLE-style questions
├── ddxplus/
│   └── ...                  # DDXPlus differential diagnosis
├── symcat/
│   └── symcat_style_dataset.jsonl
└── medbullets/
    └── medbullets_op4.json
```

### Step 5: Build Knowledge Base (Optional but Recommended)

If you have medical textbooks for RAG:

```bash
# Place textbook PDFs/text in data/knowledge/textbooks/
# Then build the Qdrant index
python3 build_knowledge_base.py
```
```bash
# Knowledge Base Download Link
通过网盘分享的文件：knowledge
链接: https://pan.baidu.com/s/1oLzFgDjJXDuAq1ip9XSTLw?pwd=qwjj 提取码: qwjj 
--来自百度网盘超级会员v7的分享
```

This indexes medical knowledge into Qdrant for retrieval during consultations.

### Step 6: Run Your First Evaluation with rag

```bash
# Single-Agent Evaluation Instructions
uv run run_single_agent_evaluation.py --datasets medqa/pubmedqa/symcat/medbullets --samples 100 --rag

# vote Evaluation Instructions
uv run run_batch_evaluation.py --datasets medqa/pubmedqa/symcat/medbullets --samples 100 --decision vote --rag

# score Evaluation Instructions
uv run run_batch_evaluation.py --datasets medqa/pubmedqa/symcat/medbullets --samples 100 --decision score --rag

# leader Evaluation Instructions
uv run run_batch_evaluation.py --datasets medqa/pubmedqa/symcat/medbullets --samples 100 --decision leader --rag
```

### Step 7: View Results

Results are saved in `results/` directory:

```
results/
├── medqa_20251219_143022.json      # Detailed JSON results
├── medqa_20251219_143022.csv       # CSV format for spreadsheets
├── medqa_20251219_143022_usage.json # API usage tracking
└── evaluation_summary.csv           # Aggregate summary across all runs
```

## Available Medical Specialists (14 Roles)

The MDT Leader dynamically selects from these specialists based on question domain:

| Role | Model | Specialty |
|------|-------|-----------|
| Oncologist | `claude-sonnet-4.5` | Cancer treatment |
| Radiologist | `gemini-2.5-flash` | Medical imaging |
| Surgeon | `gpt-5` | Surgical considerations |
| Pathologist | `claude-sonnet-4.5` | Histological analysis |
| Internist | `gpt-4o-mini` | General internal medicine |
| Cardiologist | `claude-sonnet-4.5` | Cardiovascular disease |
| Neurologist | `claude-sonnet-4.5` | Neurological disorders |
| Psychiatrist | `claude-sonnet-4.5` | Mental health |
| Nephrologist | `gpt-4o-mini` | Kidney disease |
| Pulmonologist | `gpt-4o-mini` | Respiratory disease |
| Gastroenterologist | `gpt-4o-mini` | GI and liver disease |
| Endocrinologist | `gpt-4o-mini` | Metabolic/hormonal disorders |
| Emergency Physician | `gemini-2.5-flash` | Acute care |
| Infectious Disease | `claude-sonnet-4.5` | Infections |

### Dynamic Role Selection Examples

- **Cardiac question** -> cardiologist, internist, emergency_physician
- **Cancer staging** -> oncologist, pathologist, radiologist
- **Psychiatric symptoms** -> psychiatrist, neurologist, internist
- **Kidney function** -> nephrologist, internist
- **Infection management** -> infectious_disease, internist

## Architecture

```
+---------------------------------------------------------------------+
|                          MDT System                                  |
+---------------------------------------------------------------------+
|                                                                      |
|  +----------------------------------------------------------------+  |
|  |              Qdrant Knowledge Base (Medical Textbooks)          |  |
|  |  Harrison's | Robbins | Gray's | Schwartz | Adams | DSM-5 ...  |  |
|  +----------------------------------------------------------------+  |
|         |                                                            |
|         | RAG Query (role-specific sources)                         |
|         v                                                            |
|  +----------------------------------------------------------------+  |
|  |                    MDT Leader                                   |  |
|  |  1. Assess complexity  2. Recruit specialists  3. Coordinate   |  |
|  +----------------------------------------------------------------+  |
|         |                                                            |
|         v                                                            |
|  +----------------------------------------------------------------+  |
|  |              Specialist Agents (3-5 per case)                   |  |
|  |                                                                  |  |
|  |  +------------+  +------------+  +------------+                 |  |
|  |  | Specialist | | Specialist | | Specialist |  ...             |  |
|  |  | + RAG      | | + RAG      | | + RAG      |                  |  |
|  |  +------------+  +------------+  +------------+                 |  |
|  +----------------------------------------------------------------+  |
|         |                                                            |
|         v  Scores (0-1) per option                                  |
|  +----------------------------------------------------------------+  |
|  |           Consensus Matrix (ICC Calculation)                    |  |
|  |  +----------+-------+-------+-------+-------+                  |  |
|  |  |   Role   |   A   |   B   |   C   |   D   |                  |  |
|  |  +----------+-------+-------+-------+-------+                  |  |
|  |  | Cardio.  |  0.2  |  0.8  |  0.1  |  0.1  |                  |  |
|  |  | Neuro.   |  0.1  |  0.7  |  0.2  |  0.1  |                  |  |
|  |  | Intern.  |  0.3  |  0.6  |  0.1  |  0.2  |                  |  |
|  |  +----------+-------+-------+-------+-------+                  |  |
|  |                                                                  |  |
|  |  ICC Score: 0.78 (excellent) -> Early termination              |  |
|  +----------------------------------------------------------------+  |
|         |                                                            |
|         v                                                            |
|  +-------------+                                                     |
|  |Final Answer | B (confidence: 0.85)                               |
|  +-------------+                                                     |
|                                                                      |
+---------------------------------------------------------------------+
```



## Output Files

After each run, three files are generated:

### 1. Detailed Results (JSON)
`results/{dataset}_{timestamp}.json`
- Full question text and options
- MDT answer with confidence
- All specialist reasoning per round
- ICC scores and consensus metrics

### 2. Results Summary (CSV)
`results/{dataset}_{timestamp}.csv`

| Column | Description |
|--------|-------------|
| question_id | Unique identifier |
| question | Question text (truncated) |
| correct_answer | Correct option letter |
| correct_text | Correct answer text |
| mdt_answer | MDT selected option |
| mdt_text | MDT answer text |
| is_correct | True/False |
| confidence | MDT confidence (0-1) |
| final_icc | Final ICC score |
| consensus_level | poor/fair/good/excellent |
| num_rounds | Discussion rounds |
| specialists | Specialists used |

### 3. Aggregate Summary (CSV)
`results/evaluation_summary.csv`

Appends one row per evaluation run for easy comparison across experiments.

## Consensus Measurement

The system uses **ICC(3,k)** (Intraclass Correlation Coefficient) to measure agreement:

| ICC Value | Consensus Level | Action |
|-----------|-----------------|--------|
| < 0.40 | Poor | Continue discussion |
| 0.40 - 0.60 | Fair | Continue discussion |
| 0.60 - 0.75 | Good | Continue discussion |
| >= 0.75 | Excellent | Early termination |

## Project Structure

```
marcus-medical-ai/
├── src/
│   ├── agents/
│   │   ├── base.py              # 基础代理与LLM客户端
│   │   ├── role_agent.py        # 角色代理封装
│   │   ├── mdt_leader.py        # MDT协调者（动态选人）
│   │   ├── mdt_system.py        # MDT系统编排
│   │   ├── consensus.py         # 共识与ICC计算
│   │   ├── prompt_loader.py     # YAML提示词加载器
│   │   ├── prompts.yaml         # 所有角色的系统提示词
│   │   └── roles/               # 各专科角色实现
│   │       ├── _base.py         # MedicalRoleAgent基类
│   │       ├── cardiologist.py  # 心内科
│   │       ├── emergency_physician.py
│   │       ├── endocrinologist.py
│   │       ├── gastroenterologist.py
│   │       ├── infectious_disease.py
│   │       ├── internist.py
│   │       ├── nephrologist.py
│   │       ├── neurologist.py
│   │       ├── oncologist.py
│   │       ├── pathologist.py
│   │       ├── psychiatrist.py
│   │       ├── pulmonologist.py
│   │       ├── radiologist.py
│   │       └── surgeon.py
│   ├── data/
│   │   └── loaders.py           # 数据集加载器
│   ├── evaluation/
│   │   └── metrics.py           # 评估指标
│   ├── knowledge/
│   │   └── retriever.py         # Qdrant检索（RAG）
│   ├── utils/
│   │   └── usage_tracker.py     # 令牌/成本/时延跟踪
│   └── config.py                # 配置与ROLE_MODELS
├── data/
│   └── validation/              # 验证数据集
│       ├── medqa/
│       ├── ddxplus/
│       ├── symcat/
│       └── medbullets/
├── logs/                        # 运行日志
├── results/                     # 结果输出
├── docs/                        # 文档
│   ├── experiment-design.md
│   └── 系统使用报告.md
├── run_evaluation.py            # 单次评估脚本
├── run_batch_evaluation.py      # 批量评估脚本
├── run_single_agent_evaluation.py # 单代理基线
├── build_knowledge_base.py      # 构建Qdrant索引
├── run.sh                       # Shell运行器
├── requirements.txt
├── .env                         # 环境变量
├── .env.example
└── README.md
```

## How It Works

1. **Case Assessment**: MDT Leader analyzes question complexity and domain
2. **Dynamic Team Recruitment**: Leader selects 3-5 specialists most relevant to the question
3. **RAG Retrieval**: Each specialist queries Qdrant for role-specific knowledge
4. **Initial Opinions**: Specialists score all options (0-1) with reasoning
5. **Consensus Check**: Calculate ICC
   - ICC >= 0.75 -> Final decision (excellent consensus)
   - ICC < 0.75 -> Continue discussion
6. **Discussion Rounds**: Leader summarizes, specialists update opinions
7. **Final Decision**: Leader synthesizes opinions into final answer

## Requirements

- Python 3.10+
- httpx, numpy, scikit-learn, python-dotenv
- qdrant-client, sentence-transformers
- PyYAML
- OpenRouter API key (https://openrouter.ai/keys)

## Troubleshooting

### Common Issues

**1. API Key Error**
```
OPENROUTER_API_KEY not found in environment!
```
Solution: Make sure `.env` file exists with valid API key.

**2. Dataset Not Found**
```
Data not found: data/validation/medqa/US/test.jsonl
```
Solution: Download and place datasets in `data/validation/` directory.

**3. RAG Index Missing**
```
Warning: Index not found at data/knowledge/qdrant_storage/chunks.json
```
Solution: Run `python3 build_knowledge_base.py` or use `--no-rag` flag.

**4. Rate Limiting**
If you hit API rate limits, reduce sample size or add delays between calls.
