# 储能设备边缘智能体

在储能设备（RK3588/RK1828）上部署的智能体系统，实现：
- 🎯 **快速意图识别** — BERT 轻量模型，≤100ms 识别
- 🎤 **语音交互** — Whisper ASR + pyttsx3 TTS，全离线
- 📊 **数据查询** — 实时查询 PostgreSQL 中的设备指标
- 📚 **知识问答** — 垂直领域储能知识 RAG 问答
- 🔊 **指标播报** — 语音播报设备运行状态

## 技术栈

- **意图识别**: BERT-base-chinese + ONNX Runtime
- **语音识别**: faster-whisper (CTranslate2)
- **语音合成**: pyttsx3 (系统 TTS)
- **数据库**: PostgreSQL + asyncpg
- **知识库**: ChromaDB + sentence-transformers
- **API**: FastAPI + uvicorn

## 快速开始

### 1. 配置

编辑 `.env`，配置 PostgreSQL 连接和 LLM API Key。

### 2. 启动

**Windows:**
```bat
start.bat
```

**Linux/RK3588:**
```bash
chmod +x start.sh
./start.sh
```

### 3. 访问

- API 文档: http://localhost:8000/docs
- 健康检查: http://localhost:8000/health

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/chat` | 文本对话（意图识别 + 路由） |
| POST | `/api/voice` | 语音交互（ASR + 意图 + TTS） |
| POST | `/api/tts` | 文本转语音 |
| GET  | `/api/query/latest` | 查询最新指标 |
| GET  | `/api/query/today` | 查询今日统计 |
| GET  | `/api/query/alarms` | 查询告警 |
| GET  | `/health` | 健康检查 |

## 意图分类

| 意图 | 触发词示例 | 处理方式 |
|------|-----------|----------|
| 数据查询 | "电压多少" "SOC是多少" | → PostgreSQL 查询 |
| 知识问答 | "PCS是什么" "怎么维护" | → RAG 检索 + LLM |
| 指标播报 | "播报一下" "读数据" | → 查指标 + TTS |
| 设备控制 | "重启" "关机" | → 预留接口 |
| 闲聊 | "你好" "谢谢" | → 模板回复 |

## 训练意图模型

```bash
# 安装训练依赖
pip install -e '.[train]'

# 训练 + 导出 ONNX
python -m app.intent.train
```

## 项目结构

```
├── app/
│   ├── main.py              # FastAPI 入口
│   ├── config.py            # 配置管理
│   ├── intent/              # 意图识别
│   │   ├── classifier.py    # 分类器（关键词 + ONNX）
│   │   ├── labels.py        # 意图标签
│   │   └── train.py         # 训练脚本
│   ├── asr/                 # 语音识别
│   │   └── whisper_asr.py
│   ├── tts/                 # 语音合成
│   │   └── offline_tts.py
│   ├── db/                  # 数据库
│   │   ├── connector.py     # PostgreSQL 连接
│   │   └── queries.py       # SQL 模板
│   ├── knowledge/           # 知识库
│   │   ├── loader.py        # 文档加载
│   │   ├── retriever.py     # 向量检索
│   │   └── answerer.py      # 问答生成
│   ├── agent/               # 编排层
│   │   └── orchestrator.py  # 意图路由
│   └── api/                 # API 路由
│       ├── chat.py
│       ├── voice.py
│       └── query.py
├── app/data/
│   ├── intent_train.json    # 意图训练数据
│   └── knowledge/           # 储能知识文档
├── models/intent/           # 意图模型文件
├── requirements.txt
└── start.bat / start.sh
```
