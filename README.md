# myai

一个最简化的 AI harness 框架：OpenAI 兼容模型 + 唯一工具 `bash` + 执行前人工确认 + 上下文用量显示 + 带颜色、图标和思考进度的终端界面 + 任意时刻 ESC 取消当前任务 + JSONL 会话保存与恢复。

## 特性

- **OpenAI 兼容**：通过官方 `openai` SDK 调用任意兼容 Chat Completions 的服务（OpenAI、DeepSeek、Ollama、vLLM 等）。
- **所有配置都可用命令行参数指定**：`--model`、`--base-url`、`--api-key`、`--context-window`、`--max-turns` 等，无需配置文件即可运行；也支持 `--profile` 复用 `myai.toml` 中的多模型配置。
- **只支持 `bash` 工具**：每次调用都是新的非交互 shell，返回退出码、stdout 和 stderr。
- **读取 `AGENTS.md`**：工作目录下的 `AGENTS.md` 会拼进系统提示词。
- **上下文用量显示**：每轮自动显示当前上下文占用、占上下文窗口比例（设置 `context_window` 时）以及累计输入/输出 token。
- **带颜色的终端界面**：使用图标、颜色与分隔线区分你、AI、工具确认与用量信息；支持 `--color auto/always/never` 及 `NO_COLOR`。
- **思考进度与结果摘要**：等待模型时可选择流式展示思考过程；等待模型时显示旋转进度与已用时间，并在状态条右侧灰色显示最后 N 个思考字符；每次模型调用结束后展示耗时、思考长度（接口返回 `reasoning_content` / `reasoning` 时）、token 用量与工具调用数量。
- **工具执行结果预览**：每次工具执行结束后，用灰色展示状态码和末尾 3 行输出（显示行数可配置，如 `--tool-output-lines 5`；`0` 只显示状态码）。
- **会话保存与恢复**：每次运行自动生成 session id，并把对话历史增量保存到 `~/.myai/sessions/<session_id>.jsonl`；退出时打印 `myai --resume <session_id>`，可用 `--resume` 恢复之前的会话继续对话。
- **任意时刻 ESC 取消**：等待模型响应、bash 执行或确认提示时按 ESC 都会立即停止当前任务；并行工具调用中队列里剩余的命令全部取消，对话历史保持合法，可直接继续下一轮。
- **执行前必须确认**：模型发出的每条 bash 命令都要经过用户选择，模型无法绕过。
- **中文输入友好**：交互式输入基于 `prompt_toolkit`，中文等宽字符可按字符完整退格删除，支持方向键编辑与粘贴；支持 Shift+Enter 多行输入；非 TTY（管道、重定向）自动回退到 `input()`。
- **结构清晰**：配置、模型客户端、Agent 循环、确认流程、取消机制、用量统计、界面展示、工具彼此独立，便于替换与扩展。

## 目录结构

```text
myai/
├── myai/
│   ├── cli.py          # 命令行入口与交互式 REPL
│   ├── agent.py        # 核心循环：模型 → 工具 → 模型，协调确认流程与进度回调
│   ├── llm.py          # ChatModel 协议 + OpenAI 兼容实现（含 usage / reasoning）
│   ├── config.py       # TOML / 环境变量配置加载
│   ├── approval.py     # 确认决策类型、Approver 协议、终端实现
│   ├── cancel.py       # 取消令牌、任务作用域与终端 ESC 监听
│   ├── prompt.py       # 系统提示词 + AGENTS.md
│   ├── session.py      # JSONL 会话保存、session id 生成与恢复
│   ├── usage.py        # token 用量统计与格式化
│   ├── ui.py           # 颜色、图标、思考进度、统计摘要与终端展示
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

也可以直接使用项目根目录的快速安装脚本（以可编辑模式安装到当前 `python3` 环境，并验证 `myai` 可从任意目录运行）：

```bash
./setup.sh
# 如需指定 Python 解释器：PYTHON=/path/to/python3 ./setup.sh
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

没有 `myai.toml` 时读取 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_CONTEXT_WINDOW`、`MYAI_TOOL_OUTPUT_LINES`；命令行参数仍可覆盖它们。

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
  --color {auto,always,never}  终端颜色模式（默认 auto：TTY 自动启用，尊重 NO_COLOR / TERM=dumb）
  --tool-output-lines N       每次工具执行后灰色显示的末尾输出行数（默认 3；0 只显示状态码）
  --resume SESSION_ID         恢复指定 session id 的会话
  --session-dir DIR           会话 JSONL 保存目录（默认 ~/.myai/sessions 或环境变量 MYAI_SESSION_DIR）
```

优先级：**命令行参数 > 选中的模型配置（`myai.toml` 的 `--profile`） > 无配置文件时的环境变量回退**。

交互模式下支持 `/usage` 查看上下文用量、`/reset` 清空对话上下文、`/exit`（或 `/quit`、Ctrl-D）退出；每次退出程序时都会打印当前会话的恢复命令 `myai --resume <session_id>`。

任务执行中（等待模型响应、bash 运行或确认提示）按 **ESC** 可立即停止当前任务并回到输入提示；一次性模式（`-p`）下取消会返回退出码 `130`，且 stdout 不输出回答。

终端输入由 `prompt_toolkit` 处理（行为与确认提示共用）：中文等宽字符的退格会完整删除一个字符，不会出现残留或乱码；支持方向键、Home/End、Ctrl-U 等常用编辑键。交互模式下按 `Enter` 提交，按 `Shift+Enter` 插入换行进行多行输入（支持 ESC+Enter、xterm modifyOtherKeys `CSI 27;2;13~` 与 kitty CSI-u `CSI 13;2u`，若终端未发送对应序列可在终端设置中把 Shift+Enter 映射为发送 `ESC` + `Enter`）。当 stdin/stdout 不是 TTY（如管道输入）时自动回退到内置 `input()`，此时仅支持单行输入。

## 配置说明

`myai.toml` 示例：

```toml
tool_output_lines = 3                # 工具执行后灰色显示的末尾输出行数（默认 3，可省略）
thinking_preview_chars = 200         # 思考时状态条右侧灰色显示的最后 N 个思考字符（默认 200；0 关闭）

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
| `tool_output_lines` | `--tool-output-lines` | 可选，顶层配置，工具执行后灰色显示的末尾输出行数，默认 `3`；`0` 表示只显示状态码 |
| `thinking_preview_chars` | — | 可选，顶层配置，思考过程中在状态条右侧用灰色显示的最后 N 个思考字符，默认 `200`；`0` 关闭实时思考预览 |

- API key 取值顺序：`api_key` → 环境变量 `api_key_env`。若配置了 `base_url` 但仍没有 key，会使用占位符 `not-needed` 以适配本地服务；否则启动时报错。
- `default_model` 选择顺序：显式配置 → 名为 `default` 的配置 → 文件中第一个模型。
- 首次启动会自动在 `~/.myai/config.toml` 生成默认配置文件（已存在则不覆盖），可用 `--config PATH` 显式指定其他路径。
- 未找到工作目录下的 `myai.toml` 时读取 `~/.myai/config.toml`；此时环境变量 `OPENAI_MODEL`、`OPENAI_BASE_URL`、`OPENAI_CONTEXT_WINDOW`、`MYAI_TOOL_OUTPUT_LINES` 会按字段覆盖文件中的默认模型及顶层配置。
- 既没有 `myai.toml` 也没有 `~/.myai/config.toml` 时回退环境变量：`OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`（默认 `gpt-4o-mini`）、`OPENAI_CONTEXT_WINDOW`、`MYAI_TOOL_OUTPUT_LINES`。
- 默认查找的是**工作目录**（`--cwd`）下的 `myai.toml`；`--config` 可显式指定其他路径。
- 配置文件不是必需的：不写 `myai.toml`，所有模型配置都可以直接通过命令行参数给出。

## 界面与思考进度

交互模式启动后显示带图标的横幅，提示词与回答用颜色和图标区分：

```text
🤖 myai · 模型 deepseek-chat（配置 deepseek · 上下文窗口 64,000）
📁 工作目录 /path/to/project
🔖 会话 3f9a1c2b
💡 输入 /exit 退出 · /reset 清空上下文 · /usage 查看用量
────────────────────────────────────────────────────────
```

- **思考中**：等待模型响应时在终端当前行显示旋转图标与已用时间，生成开始后还会显示当前输出速度（估算 `tok/s`；多轮工具调用会显示第 N 轮），并在同一行右侧用灰色显示模型流式返回的思考内容的最后 N 个字符（默认 N=200），方便实时查看思考过程：

```text
💭 ⠋ 思考中… 1.2s · 12.3 tok/s                           先确认目录结构再选择命令
```

  - `tok/s` 由客户端根据流式增量块的时间间隔估算（滑动 2 秒窗口）；OpenAI 标准接口本身不返回速度字段，只在最终 `usage` 中返回 `prompt_tokens` / `completion_tokens` / `total_tokens`。接口未以流式返回数据时不会显示速度。
  - 预览字符数通过 `myai.toml` / `~/.myai/config.toml` 顶层 `thinking_preview_chars = N` 配置（默认 `200`；`0` 关闭；负数或非整数会被拒绝）；终端宽度不足时会从尾部截断以保持单行右对齐。
  - 实时预览依赖接口以流式方式返回 `reasoning_content` / `reasoning` 增量；接口不返回思考内容时状态条仍会显示旋转进度、耗时与生成速度。非 TTY（管道、重定向）不播放动画也不显示预览。
- **思考结束**：每次模型调用结束后输出一行摘要，包括耗时、思考长度、token 用量与请求的工具调用数量，然后继续执行工具或显示最终回答：

```text
💭 思考完成 · 用时 1.2s · 思考 320 字 · tokens 1,200 输入 / 320 输出 · 请求 1 个工具调用
```

  - 思考长度来自接口返回的 `reasoning_content`（DeepSeek 等）或 `reasoning` 字段；接口未返回时省略该项。
  - 调用失败时显示 `❌ 思考失败 · 用时 … · 错误信息`。
  - 按 ESC 取消模型调用时显示 `🚫 思考已取消 · 用时 …`。
  - 一次性模式（`-p`）下摘要与用量一样输出到 stderr，stdout 只保留最终回答。

- **工具执行结果**：每次工具执行完成后，用灰色（ANSI `90`）展示状态码和末尾 N 行输出，默认 N=3：

```text
  🔧 bash · exit_code: 4
    5
    6
    errline
```

  - 显示行数通过 `--tool-output-lines N`、`myai.toml` 顶层 `tool_output_lines = N` 或环境变量 `MYAI_TOOL_OUTPUT_LINES=N` 配置（默认 `3`；`0` 只显示状态码，负数会被拒绝）。
  - 只显示命令实际输出（stdout / stderr 合并后）的末尾 N 行，不计 `[stdout]` / `[stderr]` 段标记；无输出时仅显示状态码，如 `  🔧 bash · exit_code: 0`。
  - 确认被取消、用户反馈取消或队列中未执行的命令不会显示该摘要；一次性模式（`-p`）下该摘要输出到 stderr，不污染 stdout。
  - 颜色由 `--color` 控制：`--color never` 或非 TTY 下为不带 ANSI 的纯文本。

颜色与图标：

- 每个环节带有对应图标：`🧑` 用户、`🤖` AI、`💭` 思考、`🔧` 工具命令、`⚠️` 确认提示、`📊` 用量、`💡` 提示、`❌` 错误。
- `--color auto`（默认）仅在 stdout 是 TTY 且未设置 `NO_COLOR`、`TERM` 不为 `dumb` 时启用颜色；`--color always` 强制启用（适合测试或保留颜色管道）；`--color never` 完全关闭 ANSI 颜色。
- 确认提示中的选项也使用颜色区分：`[回车/y] 确认执行`、`[n] 取消执行`、`输入其他内容：取消剩余全部命令并回复 AI`。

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
📊 上下文用量：上下文 1,234 / 128,000 tokens（1.0%） · 累计 5,800 tokens（输入 5,000 / 输出 800）
```

未设置 `context_window` 时：

```text
📊 上下文用量：上下文 1,234 tokens · 累计 5,800 tokens（输入 5,000 / 输出 800）
```

## 会话管理与恢复

每次启动 `myai`（交互模式与一次性模式相同）都会生成一个 8 位十六进制 session id，并把对话历史保存为一个独立的 JSONL 文件：

- 默认目录：`~/.myai/sessions/`，可用 `--session-dir DIR` 或环境变量 `MYAI_SESSION_DIR` 覆盖。
- 文件路径：`<session_dir>/<session_id>.jsonl`，每行一个 JSON 事件：

```jsonl
{"type": "meta", "version": 1, "session_id": "3f9a1c2b", "created_at": "2026-12-19T10:00:00+00:00", "cwd": "/path/to/project", "model": "deepseek-chat"}
{"type": "message", "message": {"role": "user", "content": "你好"}}
{"type": "message", "message": {"role": "assistant", "content": "你好！有什么可以帮你？"}}
```

- 每轮对话结束、按 ESC 取消以及 `/reset` 时都会把新历史增量追加到文件；`/reset` 写入一条 `{"type": "reset"}` 事件，之后加载时忽略此前消息。
- 交互模式启动横幅与会话结束后都会显示 session id；程序退出（包括 `/exit`、Ctrl-D、一次性模式执行结束）时打印恢复命令：

```text
🔖 恢复会话：myai --resume 3f9a1c2b
```

  交互模式下输出到 stdout；一次性模式（`-p`）下输出到 stderr，不污染 stdout 中的最终回答。

- 恢复会话：

```bash
myai --resume 3f9a1c2b
# 如需临时覆盖工作目录或模型配置：
myai --resume 3f9a1c2b --cwd /other/project --profile deepseek
```

  - 恢复的历史不含 system 消息：启动时仍按当前工作目录重新生成系统提示词（内置提示词 + 当前 `AGENTS.md`）。
  - 未显式指定 `--cwd` 时，恢复到会话创建时记录的工作目录，并从该目录读取 `myai.toml` 与 `AGENTS.md`；显式 `--cwd` 可覆盖。
  - 恢复后可继续正常对话，新消息会继续追加到同一个 JSONL 文件。
  - session id 不存在、格式非法或 JSONL 文件损坏时，返回退出码 `2` 并在 stderr 输出 `❌ 会话错误：…`，不会创建新会话。
  - 会话只保存消息历史；token 累计用量从本次进程重新统计。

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
── ⚠️ 需要确认：bash ────────────────────────────
  🔧 $ ls -la
──────────────────────────────────────────────────────────────
  [回车/y] 确认执行   [n] 取消执行   输入其他内容：取消剩余全部命令并回复 AI
  请选择 >
```

- 当待确认的 bash 命令超过 10 行时，默认只显示前 5 行和后 5 行，中间以 `… 省略 N 行（按 Ctrl+O 展开查看详情）` 提示；在确认提示处按 **Ctrl+O** 可展开查看全部命令行，再按一次收起。

三种选择对应行为：

| 用户输入 | 是否执行 | 返回给模型的结果 |
| --- | --- | --- |
| 直接回车 / `y` / `yes` | 执行（回车为默认选项） | 退出码、stdout、stderr |
| `n` / `no` | 仅不执行当前命令（队列中剩余命令仍会继续询问） | 当前命令已被用户取消，未执行 |
| 其他任意文本 | 不执行当前命令，并**取消队列中剩余的所有命令**（不再逐一询问） | 当前命令与剩余命令均未执行，并附上用户输入的提示，由模型直接回复或调整下一步 |

如果模型一次返回了多个 bash 调用（并行工具调用），它们会按顺序逐个询问。选择「输入其他内容」并回车后，当前命令及队列中剩余所有命令会立即全部取消，Agent 为每个调用补齐"未执行"的结果后交给模型，由 AI 直接基于反馈回复。

在任务执行的任意时刻（等待模型响应、bash 正在运行、并行命令队列中、确认提示中）按 **ESC** 都会立即停止整个当前任务：

- 正在运行的 bash 会连同整个进程组被终止（包括后台子进程）。
- 队列中尚未执行的命令不再询问、不再执行。
- 正在等待的模型请求立即放弃等待；若这是本轮的首个模型调用，还会撤回已追加的 user 消息。
- Agent 为所有被中断或取消的 tool_call 补齐 `interrupted` 结果，保持对话历史合法，之后可继续正常对话。
- 交互模式回到提示符；一次性模式输出 `🚫 已取消当前任务。` 并以退出码 `130` 结束。

取消机制位于 `myai/cancel.py`：`CancelToken` 是线程安全的取消信号，`cancellation_scope` 把它暴露给工具（`BashTool` 以约 20ms 间隔检查并终止子进程），`EscapeWatcher` 在 TTY 下以 cbreak 模式监听 ESC；确认提示输入期间会自动暂停监听，把终端交给 `prompt_toolkit`，由输入层把 ESC 转成 `TaskCancelled`。

确认逻辑集中在 `Agent._run_tool`：只要工具的 `requires_approval = True`，就一定会先经过 `Approver`，与具体工具实现解耦。`Agent.run(..., cancel_token=...)` 支持从外部注入取消令牌。

bash 工具的其他行为：

- 每次调用启动独立的 `bash -c` 进程，stdin 关闭（非交互），`cd`、环境变量等不会跨调用保留。
- 默认超时 120 秒，超时、ESC 或 Ctrl-C 会终止整个进程组；ESC/Ctrl-C 还会中止当前任务并取消队列中剩余的并行调用。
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

**替换模型客户端 / 确认方式 / 界面回调**：`Agent` 只依赖 `ChatModel.chat(...)` 和 `Approver.request(...)` 两个协议，并支持可选的 `reporter`（`on_model_start` / `on_model_end` 观察者，用于展示思考进度与摘要；额外实现 `on_tool_end(info)` 可在每次工具执行完成后收到 `ToolCallInfo`，用于展示工具输出预览），可以注入任意实现（测试中的 `FakeModel` / `FakeApprover` 以及默认的 `ConsoleReporter` 就是例子）。

## 运行测试

```bash
python -m pytest -q
```
