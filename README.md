# myai

一个最简化的 AI harness 框架：OpenAI 兼容模型 + 唯一工具 `bash` + 执行前人工确认 + 上下文用量显示。

## 特性

- **OpenAI 兼容**：通过官方 `openai` SDK 调用任意兼容 Chat Completions 的服务（OpenAI、DeepSeek、Ollama、vLLM 等）。
- **所有配置都可用命令行参数指定**：`--model`、`--base-url`、`--api-key`、`--context-window`、`--max-turns` 等，无需配置文件即可运行；也支持 `--profile` 复用 `myai.toml` 中的多模型配置。
- **只支持 `bash` 工具**：每次调用都是新的非交互 shell，返回退出码、stdout 和 stderr。
- **读取 `AGENTS.md`**：工作目录下的 `AGENTS.md` 会拼进系统提示词。
- **上下文用量显示**：每轮自动显示当前上下文占用、占上下文窗口比例（设置 `context_window` 时）以及累计输入/输出 token。
- **执行前必须确认**：模型发出的每条 bash 命令都要经过用户选择，模型无法绕过。
- **中文输入友好**：交互式输入基于 `prompt_toolkit`，中文等宽字符可按字符完整退格删除，支持方向键编辑与粘贴；非 TTY（管道、重定向）自动回退到 `input()`。
- **结构清晰**：配置、模型客户端、Agent 循环、确认流程、用量统计、工具彼此独立，便于替换与扩展。

## 目录结构

```text
myai/
├── myai/
│   ├── cli.py          # 命令行入口与交互式 REPL
│   ├── agent.py        # 核心循环：模型 → 工具 → 模型，协调确认流程
│   ├── llm.py          # ChatModel 协议 + OpenAI 兼容实现
│   ├── config.py       # TOML / 环境变量配置加载
│   ├── approval.py     # 确认决策类型、Approver 协议、终端实现
│   ├── prompt.py       # 系统提示词 + AGENTS.md
│   ├── usage.py        # token 用量统计与格式化
│   ├── console.py      # 终端行输入（中文宽字符编辑 / 非 TTY 回退）
│   └── tools/
│       ├── base.py     # Tool 抽象与参数解析
│       └── bash.py     # bash 工具
├── tests/              # pytest 测试
├── myai.example.toml   # 多模型配置示例
└── pyproject.toml
```

## 快速开始

要求 Python >= 3.11（使用标准库 `tomllib`）。

```bash
pip install -e .
```

### 方式 A：纯命令行参数（无需任何配置文件）

```bash
myai \
  --model gpt-4o-mini \
  --base-url https://api.openai.com/v1 \
  --api-key sk-... \
  --context-window 128000
```

任何 OpenAI 兼容服务同理：

```bash
myai --model deepseek-chat --base-url https://api.deepseek.com/v1 \
     --api-key sk-... --context-window 64000 -p "列出当前目录的文件"
```

### 方式 B：配置文件（多模型）

```bash
cp myai.example.toml myai.toml   # 按需修改模型与 base_url
export OPENAI_API_KEY=sk-...
export DEEPSEEK_API_KEY=sk-...

myai --profile deepseek                    # 选择 [models.deepseek]
myai --profile deepseek --model deepseek-reasoner   # 临时覆盖模型名
myai -p "列出当前目录的文件"
```

### 方式 C：环境变量回退

没有 `myai.toml` 时读取 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_CONTEXT_WINDOW`；命令行参数仍可覆盖它们。

### 命令行参数

```text
myai [选项]

  -c, --config PATH           TOML 配置文件路径（默认读取工作目录下的 myai.toml）
  -P, --profile NAME          模型配置名，对应 [models.<名称>]（默认取 default_model）
  -m, --model MODEL           模型名，覆盖配置中的 model
  --base-url URL, --url URL   OpenAI 兼容接口地址，覆盖配置中的 base_url
  --api-key KEY               API key，覆盖配置中的 api_key
  --api-key-env VAR           从环境变量 VAR 读取 API key（与 --api-key 互斥）
  --context-window TOKENS     模型上下文窗口大小，用于计算上下文占比
  -C, --cwd PATH              工作目录（默认当前目录）：bash 在此执行，并读取其中的 AGENTS.md 与 myai.toml
  -p, --prompt TEXT           一次性执行的提示词；省略则进入交互模式
  --max-turns N               单次请求内模型的最大轮数（默认 20）
```

优先级：**命令行参数 > 选中的模型配置（`myai.toml` 的 `--profile`） > 无配置文件时的环境变量回退**。

交互模式下支持 `/usage` 查看上下文用量、`/reset` 清空对话上下文、`/exit`（或 `/quit`、Ctrl-D）退出。

终端输入由 `prompt_toolkit` 处理（行为与确认提示共用）：中文等宽字符的退格会完整删除一个字符，不会出现残留或乱码；支持方向键、Home/End、Ctrl-U 等常用编辑键。当 stdin/stdout 不是 TTY（如管道输入）时自动回退到内置 `input()`。

## 配置说明

`myai.toml` 示例：

```toml
default_model = "deepseek"

[models.gpt]
model = "gpt-4o-mini"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
context_window = 128000

[models.deepseek]
model = "deepseek-chat"
base_url = "https://api.deepseek.com/v1"
api_key_env = "DEEPSEEK_API_KEY"
context_window = 64000

[models.local]                      # 本地服务通常不需要 key
model = "qwen2.5-coder:7b"
base_url = "http://localhost:11434/v1"
context_window = 32768
```

| 字段 | 对应参数 | 说明 |
| --- | --- | --- |
| `model` | `--model` | 必填，传给接口的模型名 |
| `base_url` | `--base-url` / `--url` | 可选，OpenAI 兼容接口地址；本地/第三方服务填这里 |
| `api_key` | `--api-key` | 可选，直接写 key（更推荐用环境变量） |
| `api_key_env` | `--api-key-env` | 可选，保存 key 的环境变量名，默认 `OPENAI_API_KEY` |
| `context_window` | `--context-window` | 可选，模型上下文窗口 token 数，用于计算上下文占用百分比 |
| `default_model` | `--profile` | 可选，默认使用的 `[models.<名称>]` |

- API key 取值顺序：`api_key` → 环境变量 `api_key_env`。若配置了 `base_url` 但仍没有 key，会使用占位符 `not-needed` 以适配本地服务；否则启动时报错。
- `default_model` 选择顺序：显式配置 → 名为 `default` 的配置 → 文件中第一个模型。
- 未找到 `myai.toml` 时回退环境变量：`OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`（默认 `gpt-4o-mini`）、`OPENAI_CONTEXT_WINDOW`。
- 默认查找的是**工作目录**（`--cwd`）下的 `myai.toml`；`--config` 可显式指定其他路径。
- 配置文件不是必需的：不写 `myai.toml`，所有模型配置都可以直接通过命令行参数给出。

## 上下文用量

每次模型调用的 `usage`（`prompt_tokens` / `completion_tokens`）会被自动统计：

- **上下文占用**：最近一次调用的 `prompt_tokens + completion_tokens`，即当前对话历史占用的 token 数。设置 `context_window`（或 `--context-window`）后显示 `已用 / 窗口（占比）`。
- **累计用量**：本次进程内所有模型调用的输入、输出 token 合计。
- `/reset` 只清空当前上下文占用，累计用量保留。
- 如果接口没有返回 `usage`，上下文占用显示为 `未知`。

展示位置：

- 交互模式：每轮回答后自动显示；随时可用 `/usage` 查看。
- 一次性模式（`-p`）：最终回答输出到 stdout，用量信息输出到 stderr，不污染管道输出。

示例：

```text
上下文用量：上下文 1,234 / 128,000 tokens（1.0%） · 累计 5,800 tokens（输入 5,000 / 输出 800）
```

未设置 `context_window` 时：

```text
上下文用量：上下文 1,234 tokens · 累计 5,800 tokens（输入 5,000 / 输出 800）
```

## AGENTS.md

启动时读取**工作目录**（`--cwd`，默认当前目录）下的 `AGENTS.md`，将其内容附在内置系统提示词之后，一起作为 `system` 消息发给模型：

```markdown
# 项目约定

- 始终用中文回答
- 修改代码后运行 `pytest`
- 不要执行破坏性命令
```

文件不存在或内容为空时只使用内置系统提示词。

## bash 确认流程

模型每次调用 `bash`，Agent 在执行前打印命令并询问用户：

```text
── 需要确认：bash ──────────────────────────────
  $ ls -la
──────────────────────────────────────────────────────────────
  [回车/y] 确认执行   [n] 取消执行   输入其他内容：取消并回复 AI
  请选择 >
```

三种选择对应行为：

| 用户输入 | 是否执行 | 返回给模型的结果 |
| --- | --- | --- |
| 直接回车 / `y` / `yes` | 执行（回车为默认选项） | 退出码、stdout、stderr |
| `n` / `no` | 不执行 | 命令已被用户取消，未执行 |
| 其他任意文本 | 不执行 | 命令未执行，并附上用户输入的提示，由模型据此调整下一步 |

确认逻辑集中在 `Agent._run_tool`：只要工具的 `requires_approval = True`，就一定会先经过 `Approver`，与具体工具实现解耦。

bash 工具的其他行为：

- 每次调用启动独立的 `bash -c` 进程，stdin 关闭（非交互），`cd`、环境变量等不会跨调用保留。
- 默认超时 120 秒，超时或 Ctrl-C 会终止整个进程组。
- 输出超过 20000 字符时保留首尾、截断中间。
- 仅支持 POSIX 系统（依赖 `bash` 与进程组信号）。

## 扩展

**新增工具**：继承 `Tool`，声明 `name` / `description` / `parameters`（JSON Schema），实现 `execute`，在 `cli._build_agent` 的 `tools=[...]` 中注册即可。需要人工确认的工具设置 `requires_approval = True`：

```python
from myai.tools.base import Tool, ToolError


class ReadFileTool(Tool):
    name = "read_file"
    description = "Read a UTF-8 text file from the working directory."
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    }
    requires_approval = False

    def __init__(self, cwd):
        self.cwd = cwd

    def validate(self, arguments):
        if not isinstance(arguments.get("path"), str):
            raise ToolError("argument 'path' must be a string")

    def execute(self, arguments):
        return (self.cwd / arguments["path"]).read_text(encoding="utf-8")
```

**替换模型客户端 / 确认方式**：`Agent` 只依赖 `ChatModel.chat(...)` 和 `Approver.request(...)` 两个协议，可以注入任意实现（测试中的 `FakeModel` / `FakeApprover` 就是例子）。

## 运行测试

```bash
python -m pytest -q
```
