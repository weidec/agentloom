# AgentLoom

**一个可读、可改、可验证的通用本地 agent harness。**  
Python 3.10+ · 运行时零第三方依赖 · 非交互 CLI · OpenAI-compatible provider

AgentLoom 不是提示词生成器，也不是只写工具说明书的 schema 工厂。它把模型的工具调用真正跑起来：模型决定下一步，权限策略放行或拒绝，工具在真实工作区里执行，观察写回对话，循环继续，直到得到最终答案、用 `finish` 显式结束，或触及安全上限。对话、待办、用量和恢复信息落在一个本地 JSONL 会话里。

它刻意保持小：一个进程、一套清晰的循环、十个内置工具、一个可脚本化的 CLI。除了调用你选择的模型 endpoint，没有其他隐式网络服务。

## 它包含什么

- **真实的 agent loop**：system prompt + 对话 + 工具 schema → 模型 → 权限/策略检查 → 参数校验 → 执行 → 观察 → 下一轮。
- **通用工具**：工作区文件列表/读取/原子写入/唯一匹配编辑、正则搜索、受时限的 shell、带 SSRF 守卫的公开网页抓取、待办记忆、显式 `finish`。
- **默认不交互**：没有会卡住脚本的 `[y/N]`；`safe` 默认拒绝会改文件的工具，`auto` 显式放开，拒绝会作为工具观察回到模型。
- **会话持久化与恢复**：`.agentloom/sessions/*.jsonl` 追加消息、工具观察、待办、note 和 usage；支持 `--resume`、`--continue`，能补齐崩溃时缺失的 tool 观察。
- **上下文预算**：单个工具观察会头尾截断；请求超出字符预算时按完整 tool-call 单元丢弃旧消息，完整记录仍留在会话文件里。
- **可脚本化**：文本模式 stdout 只放最终答案，`--json` 放一个机器可读对象；进度和 usage 走 stderr；退出码稳定。
- **Provider 兼容**：原生 OpenAI `tools`/`tool_calls`，另有 `auto` 机会式回退和 `json` 严格文本协议；支持 OpenAI、DeepSeek、Ollama 及类似服务。
- **扩展与验证**：本地 Python 插件 + JSON Schema；106 个标准库 `unittest`，其中 CLI 端到端测试用本地 mock provider 驱动真实 HTTP 客户端、真实循环和真实文件工具完成 write → read → final。测试不访问外网。

## 架构与执行流程

```mermaid
flowchart LR
    U["用户任务 / stdin / follow-up"] --> CLI["CLI + 配置 / profile / 会话"]
    CLI --> LOOP["Agent loop"]
    LOOP --> VIEW["构建请求视图<br/>system + 对话<br/>上下文预算与压缩"]
    VIEW --> MODEL["OpenAI-compatible provider<br/>POST /chat/completions"]
    MODEL -->|"纯文本最终回答"| FINAL["最终答案<br/>stdout / --json"]
    MODEL -->|"原生 tool_calls 或可选 JSON 回退"| POLICY["PermissionPolicy<br/>safe / auto / allow / deny"]
    POLICY -->|"拒绝"| OBS["错误观察"]
    POLICY -->|"允许"| SCHEMA["工具 Schema 校验"]
    SCHEMA --> TOOL["ToolRegistry 执行<br/>文件 / shell / fetch / todo / finish"]
    TOOL --> OBS
    OBS --> SESSION["追加会话 JSONL<br/>message / todos / usage"]
    SESSION --> LOOP
    TOOL -->|"finish(answer)"| FINAL
```

```text
system prompt + transcript
          │
          ▼
  build_model_messages() ── 超出 max_context_chars 时按原子单元压缩（仅请求视图）
          │
          ▼
  OpenAI-compatible /chat/completions
          │
          ├── 无 tool_calls ─────────────────────────────▶ 最终答案
          │
          └── tool_calls（或 auto/json 文本回退信封）
                    │
                    ▼
              policy.check()
               ├── deny ──▶ 带 denied 标记的观察
               └── allow ─▶ validate_arguments() ─▶ tool.handler()
                                                          │
                                                          ├─ finish ─▶ 最终答案（不截断）
                                                          └─ 其他 ───▶ clip_text() 观察
                    │
                    ▼
              追加 assistant / tool 消息 ──▶ 下一轮模型调用
```

更完整的工程取舍、状态机、压缩算法和威胁模型见 [docs/DESIGN.md](docs/DESIGN.md)。

## 快速开始

需要 Python **3.10+**；运行时只用标准库，不需要第三方包。在仓库根目录执行（如果 `python` 不是你的解释器，换成 `py -3` 或对应路径）：

```bash
python -m agentloom --help
```

`agentloom.cmd` 是 Windows 仓库根目录的便捷封装（要求 `python` 在 PATH 上）。也可选安装得到 `agentloom` console script：`python -m pip install -e .`。不安装也能运行全部功能和测试。

### OpenAI

默认 `base_url` 是 `https://api.openai.com/v1`，默认模型 `gpt-4o-mini`，默认从 `OPENAI_API_KEY` 读取密钥。

```bash
export OPENAI_API_KEY="sk-..."
python -m agentloom --permission-mode auto \
  "创建一个 hello.py 打印 Hello from AgentLoom，运行它，然后汇报结果。"
```

```powershell
$env:OPENAI_API_KEY = "sk-..."
python -m agentloom --permission-mode auto "列出当前目录的 Python 文件并说明用途。"
```

不想用环境变量时，可复制 `examples/config.openai.json` 填写 `api_key`，或用 `--api-key-env` 指定另一个变量名。`--api-key` 会出现在进程参数和 shell 历史里，只建议在受控脚本中使用。

### DeepSeek

`examples/config.deepseek.json`：

```json
{
  "base_url": "https://api.deepseek.com",
  "model": "deepseek-chat",
  "api_key_env": "DEEPSEEK_API_KEY",
  "permission_mode": "safe"
}
```

```bash
export DEEPSEEK_API_KEY="sk-..."
python -m agentloom --config examples/config.deepseek.json --permission-mode auto \
  "阅读这个仓库，修复失败的测试，并报告你修改了什么。"
```

PowerShell 把 `export` 换成 `$env:DEEPSEEK_API_KEY = "sk-..."`。

### Ollama（本地模型）

```bash
ollama serve
ollama pull qwen2.5-coder:7b
python -m agentloom --config examples/config.ollama.json --permission-mode auto \
  "把 TODO.md 里的第一项完成，并验证结果。"
```

`examples/config.ollama.json` 使用 `http://127.0.0.1:11434/v1` 和空 `api_key_env`，不会把环境中碰巧存在的 `OPENAI_API_KEY` 发给本地服务。模型需要支持 Ollama 的 tool calling；不同模型/版本能力不一致时，可先用 `--tool-mode json` 尝试文本回退，成功率取决于模型。

其他兼容服务（vLLM、LM Studio、各类网关）同理：指定 base URL、模型名和所需的环境变量名。AgentLoom 会在 base URL 后追加 `/chat/completions`；如果传入的 URL 已以 `/chat/completions` 结尾，则原样使用。

### 一次运行的终端示意

只是文本示意，不是真实模型输出：

```text
$ python -m agentloom --permission-mode auto --base-url http://127.0.0.1:8000/v1 \
    --model local-model "写 hello.py 并运行它"
[step 1] write_file(path='hello.py', content='print("hello")\n') -> ok
[step 2] run_shell(command='python hello.py', cwd='.') -> ok
hello
[usage] prompt_tokens=... completion_tokens=... total_tokens=... (model_calls=3, reported_by_provider=3)
已创建并运行 hello.py，输出为 hello。
```

前面的进度和 usage 都在 stderr，stdout 的最后一段是最终答案，方便管道只取答案。

## 配置与 Profile

### 配置文件如何找到

优先级从高到低：

1. `--config PATH`（显式路径，不存在则报错）
2. 环境变量 `AGENTLOOM_CONFIG` 指向的路径
3. `<workspace>/.agentloom/config.json`
4. `~/.config/agentloom/config.json`

`--profile NAME` 选择 profile；未给出时读 `AGENTLOOM_PROFILE`。profile 可写 `"extends": "other"` 继承（父在前、子覆盖；循环继承和未知 profile 会报错）。没有选中 profile 时只用 top-level 配置。

合并顺序：**内置默认值 → 配置文件 top-level → 选中的 profile 链 → 环境变量（`AGENTLOOM_BASE_URL` / `AGENTLOOM_MODEL`）→ CLI 参数**。列表字段（`allow`、`deny`、`plugin_dirs`）在 profile 中整体替换 top-level 列表；CLI 的 `--allow`、`--deny`、`--plugin-dir` 在生效列表上追加。配置中的相对 `plugin_dirs` 相对于该配置文件所在目录；CLI 的 `--plugin-dir` 相对于当前工作目录。未知键会报错而不是忽略。

**API key 解析顺序**：`--api-key` → `api_key_env` 指定的环境变量（默认 **`OPENAI_API_KEY`**）→ 配置文件里的 `api_key` → 空（不发送 `Authorization`，适合 Ollama 等本地服务）。AgentLoom **不会**自动回退到 `AGENTLOOM_API_KEY`；请显式设置 `api_key_env` 或使用默认变量名。`"api_key_env": ""` / `null` 或 `--api-key-env ""` 关闭环境变量读取，避免把无关密钥发给别的 endpoint。

**项目级指令**：工作区根目录存在 `AGENTLOOM.md` 时，其 UTF-8 文本（最多 16000 字符）会追加到 system prompt 的 “Project instructions” 区域，适合放构建/测试命令、代码风格等仓库约定。它只是模型指导，不能覆盖 `safe`/`deny`、路径守卫或网络守卫；指向工作区外的 `AGENTLOOM.md` 符号链接会被忽略。

### 配置项

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `base_url` | `https://api.openai.com/v1` | OpenAI-compatible base URL；绝对 `http(s)`，不能内嵌凭据 |
| `model` | `gpt-4o-mini` | 模型名 |
| `api_key` | `null` | 直接写在配置里的密钥；不要提交真实值，`.agentloom/` 已 gitignore |
| `api_key_env` | `OPENAI_API_KEY` | 读取密钥的环境变量名；`""`/`null` 表示不读取 |
| `temperature` | `0.2` | 0–2 或 `null`（不发送该字段） |
| `request_timeout` | `120.0` | 单次 provider HTTP 超时（秒） |
| `max_retries` | `2` | 可重试错误的额外尝试次数（0–10） |
| `max_steps` | `20` | 每次 run 最多的模型轮次 |
| `max_output_chars` | `12000` | 单个非终止工具观察的最大字符数（含截断标记） |
| `max_context_chars` | `60000` | 单次模型请求的近似字符预算；压缩只影响请求视图 |
| `max_write_chars` | `500000` | `write_file` / `edit_file` 允许的最大字符数 |
| `max_read_bytes` | `2000000` | `read_file` / `edit_file` / 搜索单个文件的最大字节数 |
| `shell_timeout` | `30.0` | `run_shell` 默认超时（秒） |
| `max_shell_timeout` | `600.0` | 单次 `run_shell` 可请求的超时上限 |
| `fetch_timeout` | `15.0` | `fetch_url` 超时（秒） |
| `max_fetch_bytes` | `200000` | `fetch_url` 最多读取的响应字节数 |
| `permission_mode` | `safe` | `safe` 或 `auto` |
| `tool_mode` | `native` | `native`、`auto` 或 `json` |
| `allow` | `[]` | 在 safe 中显式允许的工具名；不可绕过 `deny` |
| `deny` | `[]` | 永远拒绝的工具名，在 auto 中也生效 |
| `plugin_dirs` | `[]` | 插件 `.py` 文件或目录；相对路径相对于配置文件所在目录 |
| `profiles` | `{}` | 仅配置文件 top-level 可用；每个 profile 是对象，可含 `extends` |

完整类型/范围校验在装载时进行。`examples/config.profiles.json` 展示了 OpenAI、DeepSeek、Ollama 和继承示例：

```bash
python -m agentloom --config examples/config.profiles.json --profile deepseek \
  "解释这个仓库的 agent loop。"
python -m agentloom --config examples/config.profiles.json --profile deepseek-write \
  --json "修复这个 bug 并运行测试。"
```

## CLI 用法

```text
agentloom [OPTIONS] [PROMPT ...]
```

不传 prompt 会报用法错误（退出码 2），不会进入交互式输入等待。用单个 `-` 从 stdin 读取 prompt。常用选项：`--workspace DIR`、`--config PATH`、`--profile NAME`、`--base-url URL`、`--model NAME`、`--api-key KEY`、`--api-key-env VAR`、`--permission-mode {safe,auto}`、`--allow TOOL[,TOOL...]`、`--deny TOOL[,TOOL...]`、`--tool-mode {native,auto,json}`、`--plugin-dir PATH`、`--max-steps N`、`--max-output CHARS`、`--max-context CHARS`、`--json`、`--resume SESSION_ID`、`--continue`、`--version`、`--help`。

```bash
# 只读分析（默认 safe 允许读文件、搜索和抓公开网页）
python -m agentloom --config examples/config.deepseek.json \
  "总结这个仓库的测试覆盖了什么，不要修改文件。"

# 允许修改文件但禁止 shell；deny 优先于 allow/auto
python -m agentloom --permission-mode auto --deny run_shell \
  "更新 README 的安装部分并检查拼写。"

# 脚本集成：stdout 是一个 JSON 对象
python -m agentloom --config examples/config.deepseek.json --permission-mode auto --json \
  "运行测试并返回是否通过。" > result.json

# 从 stdin 读取任务
echo "列出所有 TODO 和 FIXME，并给出处理优先级。" | python -m agentloom -

# 限制模型轮次；达到上限退出码为 4，工具结果已写入会话
python -m agentloom --config examples/config.deepseek.json --max-steps 1 --permission-mode auto \
  "先创建 notes.txt，再总结。"
python -m agentloom --config examples/config.deepseek.json --resume 20260101-120000-a1b2c3d4 --max-steps 5

# 在已有最终答案后追加问题
python -m agentloom --config examples/config.deepseek.json --continue "把刚才的方案改得更保守一些。"

# 显式非原生工具协议
python -m agentloom --tool-mode json --permission-mode auto \
  "读 README 第一段，然后告诉我它讲了什么。"
```

`--resume` 后不传 prompt 时，只有会话停在“待继续”状态才会调用模型：最后一条是 user（上次 provider 失败）、tool（如达到 max_steps 或中断后修复），或修复后的 assistant tool_calls 后续。已以普通最终回答结束的会话需要给 follow-up，否则返回用法错误 2。Provider 配置不随会话持久化，恢复时使用本次命令的配置/flags；如果原会话用了自定义 endpoint/模型，请再次给出 `--config` 或 flags。

### 输出约定与退出码

- **文本模式**：stdout 只包含最终答案；`[step ...]` 进度、`[context] ...` 与 `[usage] ...` 都写 stderr。达到 `max_steps` 时 stdout 为空，原因和 usage 在 stderr。
- **JSON 模式**：stdout 是一个 JSON 对象；进度不打印。运行异常时错误对象写 stdout，同时一行 `agentloom: error: ...` 写 stderr；`max_steps` 的 JSON 只写 stdout，不额外打印 error 行。

成功结果：

```json
{
  "ok": true,
  "status": "completed",
  "session_id": "20260101-120000-a1b2c3d4",
  "final": "最终答案文本",
  "steps": 3,
  "usage": {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75, "calls": 3, "reported_calls": 3},
  "tool_calls": [
    {"step": 1, "tool": "write_file", "ok": true, "denied": false, "truncated": false, "terminal": false, "error": null},
    {"step": 2, "tool": "read_file", "ok": true, "denied": false, "truncated": false, "terminal": false, "error": null}
  ]
}
```

`status:"max_steps"` 时 `ok:false`、`final:null`，并多一个 `error:{"type":"MaxStepsReached","message":"..."}`。其他失败：`{"ok":false,"status":"error","session_id":...,"error":{"type":"...","message":"..."},"usage":...}`。若 provider 没报告 usage，`reported_calls` 为 0，token 字段为 0。

| 退出码 | 含义 |
| --- | --- |
| `0` | 完成，有最终答案 |
| `1` | 意外的内部错误（已尽量脱敏） |
| `2` | 用法/配置/工作区/会话错误（argparse 自身错误也返回 2，但输出普通 usage 文本） |
| `3` | provider HTTP、网络、协议或响应格式错误 |
| `4` | 达到 `max_steps` 仍无最终答案 |
| `130` | 被 KeyboardInterrupt 中断 |

## 内置工具

所有工具参数在调用 handler 前经过 JSON Schema 子集校验；错误、未知工具、权限拒绝都以错误观察返回给模型。`safe` 默认允许无副作用工具，拒绝 `mutating=true` 的工具；`auto` 允许所有非 `deny` 工具。工具调用按模型给出的顺序串行执行。

| 工具 | 默认 safe | 说明 |
| --- | --- | --- |
| `list_files` | 允许 | 列工作区目录；默认深度 2、不含隐藏项、最多 500 条；始终隐藏 `.agentloom`，不展示指向外部的链接 |
| `read_file` | 允许 | 读取 UTF-8 文本并带行号；`start_line`、`max_lines` 分页；返回 `total_lines`、`has_more`；拒绝二进制、非法 UTF-8 和超过 `max_read_bytes` 的文件 |
| `write_file` | **拒绝** | 原子创建/整体覆盖 UTF-8 文件；自动建父目录；限制 `max_write_chars` |
| `edit_file` | **拒绝** | 精确字面替换；`old_string` 必须唯一（除非 `replace_all=true`）且非空；歧义/找不到会报错 |
| `search_files` | 允许 | Python 正则逐行搜索，可按 `include_glob` 过滤；始终跳过 `.git`、`.agentloom`、`__pycache__`、`node_modules`、虚拟环境目录；隐藏项默认跳过；二进制跳过，超大/不可读文件跳过并计数 |
| `run_shell` | **拒绝** | `cmd.exe`（Windows）或 `/bin/sh`（POSIX）非交互执行；`cwd` 必须解析到工作区内；关闭 stdin；超时用进程树终止；输出存临时文件并限量读取；返回 JSON（`exit_code`、`timed_out`、`duration_ms`、`stdout`、`stderr`） |
| `fetch_url` | 允许（有守卫） | 仅公开 `http(s)` 文本资源；拒绝内网/回环/链路本地/保留地址和本地域名；每个 DNS 答案、每次重定向都检查；不使用环境代理；限制超时、字节数、内容类型；只做文本解码，不执行 JS |
| `update_todos` | 允许 | 用 `todos:[{content,status}]` 替换计划（`pending`/`in_progress`/`completed`），可选 `note`；写入会话，跨压缩/恢复保留 |
| `get_todos` | 允许 | 读取当前计划与 note |
| `finish` | 允许 | 显式以 `answer` 结束本次 run；答案不截断；同一轮中它之后的工具调用不会执行，而会得到 `skipped` 错误观察 |

单个工具观察超过 `max_output_chars` 时保留头（约 2/3）和尾（约 1/3），中间插入 `[... AgentLoom truncated N characters; original M chars ...]`；截断后的 JSON 不保证仍可解析，完整文件内容不受影响。`run_shell` 的 cwd 保护**不是沙箱**，`fetch_url` 有 DNS 重绑定残余风险，见下文。

## 会话、恢复与上下文预算

会话存放在 `<workspace>/.agentloom/sessions/<YYYYMMDD-HHMMSS>-<8位小写hex>.jsonl`。第一行是 `{"type":"session","version":1,"id":...,"created_at":...,"task":...,"model":...}`，后续每行是 `message`、`todos`（完整快照+note）或 `usage`（token 增量+`reported`）事件。每行追加时 flush + fsync。

- 会话文件不保存 API key，也不保存 base URL；它包含任务、模型名、完整消息/工具观察、待办、note 和 usage。读取时重放事件累计 usage；未知事件类型忽略以保留向前兼容。
- `--resume ID` 只接受 `YYYYMMDD-HHMMSS-<8 hex>` 形式；`--continue` 取当前工作区 `.agentloom/sessions` 中 mtime 最新的合法会话。它们只作用于 `--workspace` 指定的工作区。
- 如果进程在 assistant 发出 tool_calls 后、相应 tool 观察写入前异常退出，下一次 `Agent.run()` 开始前会为缺失的调用追加 `interrupted` 错误观察并持久化，让会话重新成为 provider 可接受的消息序列。
- 手工改坏 JSON 行、header 版本不匹配或 ID 不匹配会明确报 `SessionError`（退出码 2），不会静默丢历史；只自动修复末尾缺失的 tool 观察，不修复文件中段的 JSON。
- `.agentloom` 对模型的文件工具保留，整个目录已在 `.gitignore` 中。

上下文预算：`max_output_chars` 在工具观察写入会话前截断（`finish` 和原始 assistant 参数除外）；`max_context_chars` 统计整个 messages 数组紧凑 JSON 的近似字符数。超限时从最旧开始丢弃完整原子单元（assistant tool_calls + 紧随的全部 tool 观察不可拆），保留尽可能多的最新单元，并把确定性的 `[AgentLoom context note]` 加到 system 文本里，说明省略条数、被省略用户请求的摘要和工具名。若连最新单元都放不下，只截断请求视图里该单元最长的文本字段；**持久化会话不变**。这是字符预算，不是 tokenizer 精确计数；system 提示会一直保留，若预算小于 system 本身，实际请求会超预算。压缩 note 不是语义摘要器，极长历史中的细节可能丢失。

## 权限与安全模型

- **`safe`（默认）**：允许只读文件工具、`fetch_url`、计划工具和 `finish`；拒绝 `write_file`、`edit_file`、`run_shell` 以及未声明 `mutating=False` 的插件。`--allow write_file` 之类可以逐个放开。
- **`auto`**：允许所有已注册且不在 `deny` 里的工具，**包括 shell**。`deny` 永远优先于 `allow` 和 `auto`。
- 没有交互式审批。拒绝会变成 `{"ok":false,"error":"permission denied ...","denied":true}` 观察，模型可据此改计划或向用户说明需要权限。权限检查在 Schema 校验和 handler 之前；未知工具由注册表拒绝；无效参数由 Schema 校验拒绝。

**工作区边界**：文件工具共享 `Workspace.resolve()`，拒绝空路径、NUL、绝对路径、盘符/UNC、通过 `..` 或符号链接/junction 解析到工作区外的路径，以及 `.agentloom` 保留目录。它先解析真实路径再做包含性检查；`search_files` 跳过真实路径在工作区外的文件链接，`list_files` 不展示这类链接。该边界只覆盖文件工具，不覆盖 shell 命令。

**Shell 的真实边界**：`run_shell` 保证 cwd 在启动时位于工作区内、stdin 关闭、有超时和进程树终止、输出读取受限、当前 provider key 及其同名环境变量不传给子进程。它**不**保证命令不能在执行后 `cd ..`、读取工作区外的文件、访问其他主机/服务、修改用户账户下可写的任何东西，也不能保证其他环境变量中的机密不被读取。不要把 `auto`/`allow run_shell` 用于不受信任的模型或提示。真正强隔离需要容器、虚拟机或受限账户，本仓库不提供。

**网络守卫与残余风险**：`fetch_url` 只允许 `http/https` 且拒绝内嵌凭据；逐地址检查 DNS 解析结果（公网之外一律拒绝，含 loopback、私网、链路本地、组播、保留、未指定和 IPv4-mapped IPv6 中的内网地址）；拒绝 `localhost` / `*.localhost` / `*.local` / `*.internal`；每次重定向重新校验且最多 5 跳；显式绕过环境代理；限制时间、字节数和文本 content type。**残余风险**：校验时解析 DNS 与 `urllib` 真正连接时解析 DNS 是两次独立解析，标准库传输没有钉住已验证 IP，恶意 DNS 重绑定在理论上还有窗口；公开网页文本本身也可能包含提示注入。不要把 `fetch_url` 当作完整网络安全沙箱。

**凭据与日志**：不在 stdout/stderr、异常、JSON 或会话里记录 API key；Provider 只在 `Authorization` 头中使用它，且不跟随重定向。Provider HTTP 错误体中的 message 在输出前用已知 key 和常见 bearer/`sk-` 形态脱敏；`Config` repr 不显示 key；错误 URL 展示不带 query/userinfo。调用 shell 时从子进程环境移除 `api_key_env` 指向的变量以及值等于当前 provider key 的变量。这不是通用 secrets vault：模型可通过合法文件读取或自己运行的命令看到工作区/环境里的其他机密；会话也包含完整对话。请只给 AgentLoom 必要的权限和工作区。

**Provider 行为**：请求 `POST <base_url>/chat/completions`，非流式，`model`、`messages`、`stream:false`；有工具时附 `tools` 和 `tool_choice:"auto"`；`temperature` 为 `null` 时省略。仅网络/超时类错误和 HTTP 408、409、425、429、500、502、503、504 重试（可带 `Retry-After`，最长 10 秒，否则指数退避）；401/403、其他 4xx、协议错误、3xx 不重试，默认额外重试 2 次。不支持流式 SSE、图像/音频或旧式 `function_call`；只识别 `choices[0].message` 的文本和 `tool_calls`。函数 arguments 不是合法 JSON 对象时不使整个进程失败，而是作为该 tool call 的错误观察交给模型；响应缺少 choices/message 等结构损坏报 `ProviderProtocolError`（退出码 3）。

**JSON 回退**：`--tool-mode json` 不发原生 `tools`，在 system 中要求模型只回复 `{"tool_calls":[{"name":"...","arguments":{...}}]}` 或 `{"answer":"..."}` 之一；不允许 markdown fence 或额外文本，否则报协议错误。`auto` 仍发原生工具，只在纯文本恰好是 `tool_calls` 信封时回退，不把 `{"answer":...}` 当特殊信封。JSON 回退的可靠性低于原生协议，且每轮重复携带 schema。

## 添加自定义工具

在本地目录放一个 `.py` 文件，定义 `register(registry)` 并注册 `Tool`。完整可运行示例见 [examples/plugins/word_count.py](examples/plugins/word_count.py)：

```python
from agentloom.tools import Tool, ToolError, ToolResult

def word_count(args, ctx):
    path = ctx.workspace.resolve(args["path"])
    if not path.is_file():
        raise ToolError(f"not a file: {args['path']!r}")
    text = path.read_text(encoding="utf-8")
    return ToolResult(str(len(text.split())))

def register(registry) -> None:
    registry.register(Tool(
        name="word_count",
        description="Count words in one workspace text file.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        handler=word_count,
        mutating=False,  # 声明只读，safe 模式无需 --allow
    ))
```

加载方式：

```bash
python -m agentloom --plugin-dir examples/plugins --config examples/config.deepseek.json \
  "用 word_count 统计 README.md 的英文单词数。"
```

或在配置中写 `"plugin_dirs": ["examples/plugins"]`（相对路径相对于该配置文件所在目录）。目录中的 `*.py` 按文件名排序加载，`_` 开头的文件忽略；每个文件必须有可调用的 `register(registry)` 并实际注册至少一个工具，否则启动报配置错误；重名、非法工具名也会报错。

要点：handler 签名 `(arguments: dict, ctx: ToolContext) -> ToolResult`；`ctx.workspace` 复用工作区解析器，`ctx.session` 可读写待办/usage，`ctx.config` 是生效配置。抛出 `ToolError`（或任何异常）会被转换为错误观察，不会让进程崩掉；响应内容自动经过 `max_output_chars` 截断（`terminal=True` 除外）。JSON Schema 支持 `type`（含类型列表）、`enum`、`const`、`properties`、`required`、`additionalProperties`（布尔或子 schema）、`items`、`minItems`/`maxItems`、`minLength`/`maxLength`、`minimum`/`maximum`、`pattern`，其他关键字忽略。`mutating=False` 是插件声明，注册表不会检查代码是否真的只读。**插件在进程内以完整权限运行，不是沙箱**；只加载你审阅并信任的代码。使用 `ctx.workspace.resolve(path)` 复用路径穿越/链接/保留目录保护。需要显式结束 run 时可返回 `ToolResult(answer, terminal=True)`。要增加内置工具，可在 `agentloom/tools/` 新增模块并注册进 `build_default_registry()`，同时补测试与 README。

## 测试

测试只用标准库，不访问外部网络。`tests/support.py` 启动一个只绑定 `127.0.0.1:0` 的 `ThreadingHTTPServer` 模拟 OpenAI-compatible provider，按脚本返回原生 tool_calls、普通文本、HTTP 错误、坏 JSON 等并记录请求供断言。`tests/test_cli.py` 通过子进程运行真正的 `python -m agentloom`，覆盖真实 CLI、真实 provider HTTP 客户端、真实循环和真实文件工具，而不是只调用一个 mock Agent。

```bash
# 完整测试
python -m unittest discover -s tests -v

# 只跑核心端到端 CLI 循环（真实 HTTP mock + write → read → final）
python -m unittest tests.test_cli.CliTests.test_end_to_end_native_tool_loop_with_mock_provider -v

# 只跑安全/工具相关
python -m unittest tests.test_files_tools tests.test_runtime_tools -v
```

覆盖面：CLI 端到端（原生多轮工具调用、文本模式进度、安全拒绝、`max_steps` 退出码 4 + `--resume`、`--continue`、stdin、profile + 插件 + 环境变量 key、HTTP 401/坏 JSON/无 choices 退出码 3、test key 不出现在 stdout/stderr/会话）；路径 `..`、绝对路径、盘符/UNC、反斜杠穿越、嵌套穿越、保留 `.agentloom`、目录链接/junction、文件链接（有权限时）、写/编辑唯一性、分页、二进制/非法 UTF-8/大小限制、搜索过滤与截断、shell cwd、非零退出、超时与进程树、环境清理、输出头尾截断；safe/allow/auto/deny 优先级、未知工具/策略名、参数错误观察；内网/回环/链路本地/IPv4-mapped IPv6/本地域名/坏 scheme/内嵌凭据拒绝、逐地址 DNS、解析失败、重定向目标预先校验、文本 content type 列表（不发真实公网请求）；provider 请求头/体、原生 tool_calls、dict arguments、缺失 id 补齐、坏 arguments 变成 call error、坏响应格式、429 重试与 Retry-After、重试耗尽、不跟随重定向、超长响应拒绝、base URL 规范化/拒绝内嵌凭据；完整 tool loop、max_steps 恢复、finish 跳过后续调用且不截断答案、usage 缺失、上下文压缩（保留 tool 配对 + 完整会话未被修改）、超长最新单元裁剪、JSON 严格/auto 回退、坏 JSON 的保留 usage 再恢复、todo 持久化、崩溃后悬空 tool_call 修复、AGENTLOOM.md 加载；会话 JSONL 往返、usage 重放、最新会话 mtime、严格 session id、坏文件错误、未知事件兼容；配置默认值/优先级/profile 继承/未知键/范围校验/不泄露 key；示例配置/插件/项目元数据。

本地验证环境为 **Windows + 内置 Python 3.12**：`python -m unittest discover -s tests` 得到 `Ran 106 tests`、`OK (skipped=1)`；唯一的 skip 是 Windows 账号没有创建文件符号链接的权限，目录/junction 逃逸测试已用无需管理员的 NTFS junction 实际运行通过。本次没有在 Python 3.10/3.11/3.13 上本地执行，也没有配置云端 CI。测试会启动真实 Python 子进程，超时设得较宽，以便在繁忙机器上仍然稳定。

## 与其他项目的差异

下面是定性比较，不是功能对照表，也不声称任何项目的当前细节；请以各自最新文档为准。

| 项目类型 | 代表例子 | 典型重心 | AgentLoom 的取舍 |
| --- | --- | --- | --- |
| 商业编码代理 CLI/IDE 产品 | Claude Code、Codex CLI 等 | 成熟的终端/IDE 体验、权限 UX、沙箱/云端集成、生态连接器 | AgentLoom 更小、更可读可改；不提供它们的托管沙箱、IDE 集成和生态，不逐项对标 |
| 完整 agent 平台 | OpenHands 等 | 容器化运行环境、远程工作区、Web UI、多组件/多代理 | AgentLoom 是单进程本地 CLI；没有容器、远程执行、Web 工作台或团队功能 |
| Agent 应用框架 | LangChain、LlamaIndex 等 | 作为库组合模型、检索、工具和编排；生态广 | AgentLoom 不是通用库，而是自带循环和工具的可运行应用骨架；功能面窄得多 |
| 编码专用助手 | Aider 等 | 以 git diff、仓库地图和交互式 pair-programming 为中心 | AgentLoom 更通用（shell、抓取、计划、普通文件任务），但没有自动 commit、repo map 或交互式会话 UX |
| 提示词/技能/schema 生成器 | 各类 prompt builder | 产出一段提示词或工具描述 JSON | AgentLoom 实际执行工具循环、做策略/参数校验、记录观察、恢复会话；schema 只是其中的接口层 |

如果你需要成熟的沙箱、多代理、MCP、远程平台或 IDE 深度集成，直接使用那些项目更合适。AgentLoom 适合“想读清一个完整本地 harness 如何工作、想用 stdlib 改自己的循环/工具、或需要一个可脚本化的小型本地 runner”的场景。

## 诚实的限制

- **没有 OS 级沙箱**：`auto` 或 `allow run_shell` 允许的命令可以访问当前用户有权限的主机资源。安全边界只有文件工具的路径守卫、工具级策略和网络守卫。不要把它当成不可信代码的多租户执行环境。
- **没有交互式审批、流式输出、并行工具、取消按钮或 Web UI**：只有非交互 CLI；工具按顺序执行；provider 必须返回完整 JSON 响应。
- **上下文预算按字符而非 tokenizer**：中文/代码/JSON 转义的 token 比例不同；预算只是防止上下文无限增长的近似闸门。system 提示始终保留，可能单独超预算。压缩 note 不是 LLM 生成的语义摘要，截断后的 JSON 可能不再可解析。
- **`fetch_url` 不是完整网络隔离**：DNS 重绑定残余窗口、公开内容的提示注入、仅文本（不执行 JS、不拿二进制/图像/PDF）、忽略环境代理；不会自动登录或处理复杂 cookie/CSRF。
- **模型兼容性依赖 provider**：只做非流式 OpenAI chat-completions 子集；不是所有兼容服务都可靠支持 tools、tool_choice、system 协议或工具调用中的并行请求。原生协议优先，JSON 回退是降级选项而非等价替代。
- **文件能力仅 UTF-8 文本**：没有二进制编辑、图像/PDF/DOCX/XLSX、编码探测或补丁格式 diff；`read_file` 默认只返回 200 行；编辑要求精确字面匹配。
- **没有检索/RAG、嵌入向量、长期语义记忆、知识库、多代理/子代理、MCP、技能市场、自动 git 提交、浏览器自动化或 IDE 插件**。todo/note 是会话内的轻量计划记忆，不是长期知识库。
- **插件是受信任的进程内 Python**：没有插件沙箱、依赖隔离或签名校验；`mutating` 只是声明，不验证行为。
- **密钥卫生是有限防护**：不记录 provider key、脱敏常见错误输出、清理 shell 中同名/同值的环境变量，但不是 secrets vault；会话记录和工具输出可能包含业务机密；没有静态加密、留存策略或访问控制。
- **会话格式是 v1 本地格式**：没有迁移工具；严格拒绝损坏 JSON 行（只自动修复末尾缺失的 tool 观察）；不支持跨设备同步、多写者并发、撤销或 fork。没有文件锁；两个进程同时写同一会话或工作区不受保护。
- **验证范围有限**：实际只在 Windows + Python 3.12 上跑过完整测试；尚未在 Python 3.10/3.11/3.13 或 Linux/macOS 上执行；无文件符号链接权限时相关测试会 skip（目录 junction 测试已运行）。
- **`agentloom.cmd` 假定 `python` 在 PATH 上**，不会自动寻找某个特定 Python 安装。当前不包含 POSIX 仓库根 shell shim（包目录与无扩展名脚本同名冲突），推荐 `python -m agentloom` 或安装后的 `agentloom`。
- **没有速率限制/配额系统**；超出 provider 限制由 provider 报错。Provider 模型返回的 `finish_reason:"length"` 不会被特殊处理。

## 项目结构

```text
agentloom/
├── agentloom/
│   ├── __init__.py / __main__.py
│   ├── agent.py           # 循环、上下文压缩、finish 路径
│   ├── cli.py             # CLI、输出、退出码
│   ├── config.py          # JSON 配置、profile、优先级与校验
│   ├── errors.py          # 异常类型
│   ├── policy.py          # safe/auto/allow/deny
│   ├── prompts.py         # system prompt / AGENTLOOM.md / JSON 协议
│   ├── provider.py        # OpenAI-compatible HTTP + 解析 + 回退
│   ├── sessions.py        # JSONL 会话、usage、恢复
│   ├── util.py            # 截断、脱敏、JSON helpers
│   ├── workspace.py       # 工作区路径解析
│   ├── py.typed
│   └── tools/
│       ├── __init__.py / base.py
│       ├── files.py       # 文件/搜索工具
│       ├── shell.py       # run_shell
│       ├── web.py         # fetch_url + 守卫
│       ├── control.py     # todos + finish
│       └── plugins.py     # 插件装载
├── tests/                 # unittest + 本地 mock provider
├── examples/              # provider 配置、profile、word_count 插件
├── docs/DESIGN.md         # 设计说明
├── agentloom.cmd
├── pyproject.toml
├── LICENSE                # MIT, 2026 AgentLoom contributors
└── README.md
```

## License

[MIT](LICENSE) © 2026 AgentLoom contributors


---

<!-- series-index -->
## 同系列：7 个方向，7 个独立仓库

这是「AI 工具 · 7 个方向」系列之一。每个方向拆成独立项目，可以单独下载、运行、反馈：

- [创作 · BrandLoom](https://github.com/weidec/brandloom) — 本地品牌视觉生成工作台
- [营销 · RankLens](https://github.com/weidec/ranklens) — 本地 SEO / GEO 内容审计
- [广告 · AdLoom](https://github.com/weidec/adloom) — 付费投放预算与实验作战室
- [短视频 · ClipWright](https://github.com/weidec/clipwright) — 本地 9:16 短视频剪辑台
- **Agent 智能体 · AgentLoom**（本仓库）— 通用本地 Agent Harness
- [游戏 · LowPoly Lab](https://github.com/weidec/lowpoly-lab) — 游戏低模 3D 资产生成器
- [3D · MeshMint](https://github.com/weidec/meshmint) — 文本 / 图片 → 真实 3D 模型

每个仓库都有自己的 README、测试、许可证与可下载产物；没有把 21 个小工具揉进一个平台。
