# AgentLoom 设计说明

本文记录 AgentLoom 0.1 的工程取舍、关键不变量和已知边界。用户向文档见 [README](../README.md)。

## 1. 目标与边界

AgentLoom 是一个**本地、单进程、非交互的通用 agent harness**。它把“模型决定下一步 → 策略检查 → 执行真实工具 → 把观察写回对话 → 再次询问模型”做成一个可运行、可检查、可恢复的循环，而不是生成提示词或工具描述。

设计目标：Python 3.10+ 且运行时只用标准库；提供文件、搜索、受限 shell、公开网页抓取、计划记忆和 finish；默认安全但不交互；会话、待办、用量写入本地 JSONL 并支持恢复；原生 OpenAI `tools`/`tool_calls` 优先，另有可选严格 JSON 文本回退；测试不访问外网。

非目标：不是操作系统沙箱/容器平台、多代理编排器、RAG 平台、MCP 客户端、IDE 插件或 Web 工作台；不做流式输出、并行工具、精确 tokenizer 计费或跨设备同步。

## 2. 模块地图

| 模块 | 职责 |
| --- | --- |
| `agentloom/cli.py` | 参数解析、配置装载、单次运行、JSON/文本输出、退出码 |
| `agentloom/config.py` | JSON 配置、profile 继承、环境变量与 CLI 优先级、取值校验 |
| `agentloom/provider.py` | HTTP 客户端、响应校验、usage/tool_calls 规范化、重试、JSON 回退解析 |
| `agentloom/agent.py` | 核心循环、上下文预算、finish 路径、调用轨迹 |
| `agentloom/policy.py` | 静态权限判定 |
| `agentloom/sessions.py` | 追加式 JSONL 会话、usage 重放、损坏尾部修复 |
| `agentloom/workspace.py` | 工作区相对路径解析与包含性检查 |
| `agentloom/tools/base.py` | `Tool` 定义、JSON Schema 子集校验、注册表、统一截断 |
| `agentloom/tools/files.py` | `list_files` / `read_file` / `write_file` / `edit_file` / `search_files` |
| `agentloom/tools/shell.py` | `run_shell`、超时、进程树终止、输出缓冲、密钥环境变量清理 |
| `agentloom/tools/web.py` | `fetch_url`、SSRF 地址守卫、重定向检查、响应大小/类型限制 |
| `agentloom/tools/control.py` | `update_todos` / `get_todos` / `finish` |
| `agentloom/tools/plugins.py` | 加载本地 `.py` 工具插件 |
| `agentloom/prompts.py` | 系统提示、项目 `AGENTLOOM.md` 指令、JSON 协议说明 |

## 3. 循环状态机

一次 `Agent.run()`：

1. 如果会话尾部是崩溃留下的 assistant `tool_calls` 而没有对应 tool 结果，先补齐“interrupted”错误观察。之后才接受新用户消息或继续未完成任务。
2. 追加用户消息（新任务或 follow-up）。
3. 当 `steps < max_steps`：
   1. 构造 system + 对话的请求视图，超出 `max_context_chars` 则压缩（§6）。
   2. 调 provider；选择是否附带工具 schema（`tool_mode=json` 时不附带）。
   3. 把 usage 增量记入会话，即使随后的 JSON 回退解析失败也已记账。
   4. 如有需要，执行 `auto`/`json` 的文本回退解析；追加 assistant 消息。
   5. 若没有工具调用：非空文本即最终答案，返回 `completed`；空文本属于协议错误。
   6. 有工具调用：按顺序对每个 call 做参数处理、策略判定、Schema 校验、执行，追加 tool 观察；`finish` 之后的同一轮剩余 call 写入 `skipped` 观察而不执行。
4. 到达 `max_steps` 仍无最终答案：返回 `max_steps`（CLI 退出码 4）。已经执行的工具不会回滚。

`max_steps` 统计**模型轮次**，不是工具次数。第 `max_steps` 次模型回复若请求了工具，这些工具仍会执行，然后循环停止，以便 `--resume` 时模型能看到结果。

错误分层：工具业务失败、权限拒绝、Schema 不通过、未知工具、工具参数 JSON 损坏，都变成 tool 观察，循环继续；Provider HTTP/网络/响应格式错误和 JSON 严格模式下的坏信封向上抛出，CLI 退出码 3，已追加的会话与 usage 保留；会话磁盘错误、坏配置、坏会话 ID 退出码 2。

## 4. 消息与工具调用

会话使用 OpenAI chat-completions 形状：用户/assistant 文本消息；带 `tool_calls` 的 assistant 消息（函数参数是 JSON 字符串）；`role:"tool"` 且带 `tool_call_id` 的观察消息。

Provider 层会把缺失的 tool call id 合成 `call_<hex>`，把 dict 形式的 arguments 规范化，把不合法的参数字符串保留原样并携带 `argument_error`；Agent 会把参数错误变成该 call 的错误观察，而不是让进程崩掉。`finish(answer)` 是显式终止路径，其内容不截断；普通的不带 tool_calls 的 assistant 文本也是最终答案。

## 5. 工具协议

`Tool` 包含 name、description、JSON Schema parameters、handler、`mutating` 标记与 tags。参数校验实现 JSON Schema 的一个子集：`type`（含类型列表）、`enum`、`const`、`properties`、`required`、`additionalProperties`（布尔或子 schema）、`items`、`minItems`/`maxItems`、`minLength`/`maxLength`、`minimum`/`maximum`、`pattern`。未知关键字忽略。

所有非终止工具的最终观察都会经过 `clip_text(content, max_output_chars)`：保留约三分之二头部和三分之一尾部，中间写明截断字符数，总长度不超过上限。截断后的 JSON 不保证还能解析。原始 assistant 参数不被截断；tool 观察在写入会话前已经截断。`finish` 是唯一不截断的工具。

`read_file` 默认最多 200 行并有 `total_lines` / `has_more`；`edit_file` 要求精确子串唯一（除非 `replace_all=true`）；`write_file` 用同目录临时文件 + `os.replace` 原子替换。`search_files` 跳过 `.git`、`.agentloom`、`__pycache__`、`node_modules` 和常见虚拟环境目录，跳过超大/不可读/二进制文件，前两类会计数。

## 6. 上下文预算与压缩

`max_context_chars` 是近似字符预算，不是 tokenizer 计数；估算值是整个 messages 数组紧凑 JSON 序列化后的字符数，包含 system。

压缩以**原子单元**为单位：一个带 `tool_calls` 的 assistant 消息和紧随其后的全部 tool 观察不可拆开。超预算时：从最旧的单元开始丢弃，保留尽可能多的最新完整单元，保证不产生孤立的 tool 消息；在 system 文本末尾追加确定性的 `[AgentLoom context note]`，说明省略消息数、预算、被省略用户请求的短摘要和工具名；若连最新的单个单元都放不下，只对该请求视图截断该单元最长的文本字段（包括 tool 参数 JSON 字符串），完整内容仍在会话文件中。

压缩只影响发送给模型的视图，不修改持久化会话。System 提示始终保留；若 `max_context_chars` 小于 system 提示本身，实际请求会超预算。note 不是语义摘要器，极长历史中的细节可能丢失。

## 7. 权限与工作区边界

策略是纯静态、不弹确认的：`deny` 永远优先；`auto` 允许所有不在 `deny` 中的已注册工具；`safe`（默认）允许只读文件工具、`fetch_url`、计划工具、`finish`，拒绝 `write_file`、`edit_file`、`run_shell` 和未声明 `mutating=False` 的插件。拒绝会作为 tool 观察返回，并带可操作提示。

工作区边界由 `Workspace.resolve()` 统一实施：拒绝空路径、NUL、绝对/盘符/UNC 路径、通过 `..` 或符号链接/junction 逃逸的路径；`.agentloom` 为保留目录，文件工具不能读写或列出它。解析先 `resolve()` 再判断 `is_relative_to(root)`。搜索会对每个候选文件再次检查真实路径，`list_files` 不展示指向外部的链接。

**`run_shell` 只有 cwd 约束，不是 OS 沙箱。** 命令本身可以 `cd ..`、读取用户有权限的任何路径、访问网络或启动子进程。`safe` 默认禁止它；`auto` 或显式 `allow run_shell` 意味着信任模型给出的命令。插件是进程内任意 Python，同样不受沙箱保护。需要强隔离时，应在容器/虚拟机/受限账户中运行本工具。

## 8. 网络守卫

`fetch_url` 的步骤：只允许 `http`/`https`，拒绝 URL 内嵌凭据、空白/控制字符和超过 4096 字符的 URL；拒绝 `localhost`、`*.localhost`、`*.local`、`*.internal`，对 DNS 解析结果中的每一个地址检查 `ipaddress` 的全局可达性，拦截 loopback、私网、链路本地、组播、保留、未指定地址及 IPv4-mapped IPv6 中的非公网地址；每次重定向重新校验，最多 5 次；显式传入空 `ProxyHandler({})`，避免代理绕过检查或加入凭据；时限 `fetch_timeout`，最多读取 `max_fetch_bytes + 1` 字节；只接受文本类 content type，按 charset 解码。

**残余风险：** 校验时解析了一次 DNS，而 `urllib` 真正连接时会再次解析；标准库传输没有把已验证的 IP 钉住，恶意 DNS 重绑定在理论上仍可能穿过检查窗口。公开网页文本也可能包含提示注入；守卫只解决网络边界，不解决内容可信度。

Provider 请求另有不同策略：不跟随 HTTP 重定向，避免把 `Authorization` 转发到别处；它遵循环境代理设置。Provider 响应体上限是 8,000,000 字节。

## 9. 密钥处理

API key 只放在 provider 请求的 `Authorization: Bearer` 头里，不写入日志、异常、JSON 结果或会话。`Config.api_key` 的 dataclass repr 被关闭；CLI 错误输出对已知 key 和常见 bearer/`sk-` 形态做兜底脱敏；Provider 不跟随重定向；HTTP 错误 body 提取出的 message 在展示前脱敏；显示用 endpoint 去掉 query/userinfo。调用 `run_shell` 时从子进程环境移除 `api_key_env` 指向的变量以及值等于当前 provider key 的变量。命令仍可读取其他环境机密、工作区 `.env` 等，这不是通用环境隔离。会话文件可能包含任务、模型回答和工具观察，请像保护本地工作记录一样保护 `.agentloom/`。

## 10. 会话格式

路径：`<workspace>/.agentloom/sessions/<YYYYMMDD-HHMMSS>-<8位hex>.jsonl`。第一行是 `type:"session", version:1, id, created_at, task, model` 的 header；后续事件为 `message`、`todos`（完整待办快照和 note）和 `usage`（一次模型调用的 token 增量与 `reported` 标志）。读取时重放 usage 得到累计值，未知事件类型忽略以保留向前兼容。每行追加时 flush + fsync。

`--resume ID` 精确打开；`--continue` 打开目录中 mtime 最新的合法会话。没有新 prompt 时，仅当最后一条是 user、tool，或修复后的 tool 时才继续；已完成会话需要显式 follow-up。`repair_incomplete_tail()` 只为末尾未闭合的 tool calls 补错误观察并持久化，不修复文件中段的 JSON 语法错误；损坏的 JSON 行明确报 SessionError。会话只持久化消息、待办和 usage，不持久化 provider 配置；恢复时使用当次 CLI 的配置、profile、flags 和环境变量，`model` 字段仅为记录。

## 11. Provider 兼容与 JSON 回退

请求为 `POST <base_url>/chat/completions`，若 base URL 已以 `/chat/completions` 结尾则原样使用。请求包含 `model`、`messages`、`stream:false`；有工具时附 `tools` 和 `tool_choice:"auto"`；`temperature` 可空。

仅重试连接/超时类网络错误及 HTTP 408/409/425/429/500/502/503/504。重试间隔指数退避（0.5s、1s、…，封顶 4s），有 `Retry-After` 时取不超过 10s 的数值。401/403/其他 4xx、协议错误、3xx 不重试。默认最多额外重试 2 次。

`tool_mode`：`native`（默认）发送原生工具 schema 并读取 `message.tool_calls`；`auto` 仍发原生工具，若模型只返回文本且该文本**恰好**是 `{"tool_calls":[{"name":"...","arguments":{...}}]}` 信封则按工具调用处理，否则当普通最终文本，不会把 `{"answer":...}` 当特殊信封；`json` 不发 `tools`，在 system 中追加严格协议说明，模型必须只回复 `tool_calls` 或 `answer` 信封之一，不允许 markdown fence/额外文本，不符合则 `ProviderProtocolError`。JSON 回退的可靠性低于原生协议，且每轮都要重复携带工具 schema。

## 12. CLI 契约

文本模式：进度（tool 名、简短参数预览、ok/denied/error、截断标记）和 `[usage]` 写 stderr；最终答案只写 stdout。JSON 模式：stdout 只有一个 JSON 对象，不打印进度。

成功/最大步数 JSON 字段：`ok`、`status`（`completed` 或 `max_steps`）、`session_id`、`final`、`steps`、`usage`（`prompt_tokens` / `completion_tokens` / `total_tokens` / `calls` / `reported_calls`）、`tool_calls`（每项 `step`、`tool`、`ok`、`denied`、`truncated`、`terminal`、`error`）。`max_steps` 时 `ok:false`、`final:null`，并带 `error:{type:"MaxStepsReached",message}`。运行失败 JSON 为 `ok:false,status:"error",session_id,error:{type,message},usage`。

退出码：0 完成；1 意外内部错误；2 用法/配置/会话/工作区错误（argparse 自身错误也走 2，但输出普通 usage 文本）；3 provider 错误；4 达到 max_steps；130 用户中断。

## 13. 测试策略

`tests/support.py` 内的 `MockOpenAIServer` 绑定 `127.0.0.1:0`，按脚本返回原生 tool_calls、纯文本、HTTP 错误、坏 JSON 等并记录请求。测试不使用真实模型或外网。`test_cli.py` 通过子进程执行 `python -m agentloom`，覆盖真实 CLI、真实 provider HTTP 客户端、真实循环和真实文件工具；其余测试覆盖路径穿越/链接/保留目录、Schema、编辑唯一性、搜索过滤、shell cwd/超时/进程树/输出截断/环境清理、策略优先级、SSRF 地址与重定向、provider 解析和重试、JSON 回退、会话重放/尾部修复、上下文压缩、配置/profile/优先级和示例配置/插件。测试启动真实 Python 子进程，超时设置较宽以容忍繁忙机器。

Windows 上没有创建文件符号链接权限时，对应的个别链接测试 skip；目录逃逸在 Windows 上用无需管理员权限的 NTFS junction 运行，在 POSIX 上用目录 symlink。本地交付验证只在 Python 3.12 / Windows 上执行，未在其它版本或平台上运行。

## 14. 后续可扩展点

在不动核心状态机的前提下，可以增加：流式 SSE、真实 tokenizer 估算、更细的逐工具规则/确认回调、MCP 客户端、并行只读工具、容器化 shell 后端、Web UI 与会话搜索。当前版本有意不包含这些。
