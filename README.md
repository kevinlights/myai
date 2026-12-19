# myai

一个最简化的 AI harness 框架：OpenAI 兼容模型 + 唯一工具 `bash` + 执行前人工确认。

## 特性

- **OpenAI 兼容**：通过官方 `openai` SDK 调用任意兼容 Chat Completions 的服务（OpenAI、DeepSeek、Ollama、vLLM 等），支持在 `myai.toml` 中定义多个命名模型。
- **只支持 `bash` 工具**：每次调用都是新的非交互 shell，返回退出码、stdout 和 stderr。
- **读取 `AGENTS.md`**：工作目录下的 `AGENTS.md` 会拼进系统提示词。
- **项目根即工作目录**：`--cwd`（默认当前目录）同时决定 `myai.toml`、`AGENTS.md` 的查找位置以及 bash 的执行目录。
- **执行前必须确认**：模型发出的每条 bash 命令都要经过用户选择，模型无法绕过。
- **结构清晰**：配置、模型客户端、Agent 循环、确认流程、工具彼此独立，便于替换与扩展。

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

### 方式 A：零配置（环境变量）

不创建 `myai.toml` 时，直接读取环境变量，默认指向 OpenAI 官方接口：

```bash
export OPENAI_API_KEY=sk-...
# 以下可选：
export OPENAI_MODEL=gpt-4o-mini
export OPENAI_BASE_URL=https://api.openai.com/v1

myai
```

### 方式 B：配置文件（多模型）

```bash
cp myai.example.toml myai.toml   # 按需修改模型与 base_url
export OPENAI_API_KEY=sk-...
export DEEPSEEK_API_KEY=sk-...

myai --model deepseek            # 选择 [models.deepseek]
myai -p "列出当前目录的文件"       # 一次性执行
```

### 命令行参数

```text
myai [选项]

  -c, --config PATH     TOML 配置文件路径（默认读取工作目录下的 myai.toml）
  -m, --model NAME      使用的模型配置名（默认取 default_model）
  -C, --cwd PATH        工作目录（默认当前目录）：bash 在此执行，并读取其中的 AGENTS.md 与 myai.toml
  -p, --prompt TEXT     一次性执行的提示词；省略则进入交互模式
  --max-turns N         单次请求内模型的最大轮数（默认 20）
```

交互模式下支持 `/reset` 清空对话上下文、`/exit`（或 `/quit`、Ctrl-D）退出。

## 配置说明

`myai.toml` 示例：

```toml
default_model = "deepseek"

[models.gpt]
model = "gpt-4o-mini"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"

[models.deepseek]
model = "deepseek-chat"
base_url = "https://api.deepseek.com/v1"
api_key_env = "DEEPSEEK_API_KEY"

[models.local]                      # 本地服务通常不需要 key
model = "qwen2.5-coder:7b"
base_url = "http://localhost:11434/v1"
```

| 字段 | 说明 |
| --- | --- |
| `model` | 必填，传给接口的模型名 |
| `base_url` | 可选，OpenAI 兼容接口地址；本地/第三方服务填这里 |
| `api_key` | 可选，直接写 key（更推荐用环境变量） |
| `api_key_env` | 可选，保存 key 的环境变量名，默认 `OPENAI_API_KEY` |

- API key 取值顺序：`api_key` → 环境变量 `api_key_env`。若配置了 `base_url` 但仍没有 key，会使用占位符 `not-needed` 以适配本地服务；否则启动时报错。
- `default_model` 选择顺序：显式配置 → 名为 `default` 的配置 → 文件中第一个模型。
- 未找到 `myai.toml` 时回退环境变量：`OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`（默认 `gpt-4o-mini`）。
- 默认查找的是**工作目录**（`--cwd`）下的 `myai.toml`；`--config` 可显式指定其他路径。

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
  [y] 确认执行   [n] 取消执行   输入其他内容：取消并回复 AI
  请选择 >
```

三种选择对应行为：

| 用户输入 | 是否执行 | 返回给模型的结果 |
| --- | --- | --- |
| `y` / `yes` | 执行 | 退出码、stdout、stderr |
| `n` / `no` / 直接回车 | 不执行 | 命令已被用户取消，未执行 |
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
