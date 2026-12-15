# Hermes SkillCompiler

Standalone MIT plugin for **Hermes Agent v1.0.4+** and Python **3.11–3.14**.
It turns repeatable parts of a Markdown skill into checked Python functions and
pauses for agent judgment where a program cannot be verified. The runtime uses
the standard library, including SQLite. No separate API key or peer plugin is required.

Based on Chengyu Yang et al., [*Compile Away Uncertainty: Self-Evolving Agent Skills via
Programmatic Compilation*](https://arxiv.org/abs/2610.39508), arXiv:2610.39508v1.
This is an independent implementation. The paper's benchmark results are not
measurements of this plugin. [繁體中文](#繁體中文)

## Install and try it

Place this checkout under the active Hermes profile's `plugins/skillcompiler/`.
Run these commands from the checkout, then restart the Hermes session.

```sh
hermes plugins validate .
hermes plugins doctor .
hermes plugins enable skillcompiler
hermes skillcompiler doctor
```

Hermes reserves `/skills`, so the plugin uses **`/skillc`**. Load the bundled
guide as `skillcompiler:skillcompiler`. The CLI offers `hermes skillcompiler list`,
`compile NAME`, `bank` and `doctor`. Hermes skips plugin CLI registration in
host isolation mode. In that mode use the tools and slash commands.

```text
/skillc compile clean-label Trim whitespace from the input string, then return it in lowercase.
/skillc run clean-label "  Tea  "
/skillc list
/skillc bank
/skillc review
```

With a verified program the result is `"tea"`. If the run pauses, follow the
returned guidance and use `/skillc resume NAME CHECKPOINT JSON` in that session.
With no inline procedure, `/skillc compile NAME` looks up an installed SKILL.md
through the Hermes skill catalog. Model-dependent actions use `ctx.llm.complete`
on the host's configured model. Execution of a compiled plan makes no model calls.

| Tool in toolset `skillcompiler` | Use |
| --- | --- |
| `skill_compile` | Supply `name`, optionally `content` (Markdown or a typed plan), `version`, `description`, `when_to_use`. Returns a runnable candidate. |
| `skill_run` | Supply `name`, `action="run"`, `input`, and an optional stable `run_id`. Use `load_only=true` for inspection. Resume with `action="resume"`, `checkpoint`, and `input` or a listed `asset_id`. For a local failure use `action="repair"`, `trace_id`, `feedback` and optionally `step`. |
| `skill_bank` | Choose `view` from `skills`, `assets`, `traces`, `ledger`, `catalog`, `evidence`. Filter skills by `name` or rank by `query`. Retrieve a session trace by `trace_id`, or compare code and evidence by `asset_id`. |
| `skill_propose` | Send `op` (`add`, `revise`, `retire`), `name`, `purpose`, `evidence` (past IDs), and the proposed `description`, `when_to_use`, `content`. Omit content to adopt an existing compiled candidate. |

Use lowercase names of up to 48 letters, digits and separating hyphens. The
following offline example provides a typed skeleton directly. Its model double
supplies only source code. The subprocess checks and SQLite operations are real.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from skillcompiler import SkillCompiler

plan = {"input_type": "string", "operations": [
    {"op_id": "trim", "capability": "trim whitespace", "mode": "programmatic",
     "inputs": ["string"], "bind": ["input"], "output_type": "string",
     "preconditions": True, "postconditions": "Remove surrounding whitespace",
     "check": "out == args[0].strip()", "guidance": "Preserve inner spaces",
     "effectful": False, "cases": [{"args": [" Tea "], "want": "Tea"}]},
    {"op_id": "label", "capability": "judge tone", "mode": "agent_guided",
     "inputs": ["string"], "bind": ["trim"], "output_type": "string",
     "postconditions": "Give one tone label", "guidance": "Use the conversation"}
]}

def model(purpose, system, request_json):
    assert purpose == "skill-program"
    return {"program": {"python": "def run(x): return x.strip()"}}

with TemporaryDirectory(dir=".") as folder:
    with SkillCompiler(Path(folder) / "assets.sqlite3", model) as engine:
        engine.compile("tone", plan)
        pause = engine.run("tone", "chat", " Tea ", run_id="r1")
        assert pause["args"] == ["Tea"]
        done = engine.resume("tone", "chat", pause["checkpoint"], "neutral")
        assert done["output"] == "neutral"
```

## Paper algorithms

* **III-A, III-B1, Eq. (1)**. `OperationContract` represents κ = ⟨I, O, pre,
  post, check, g⟩. Inputs are ordered JSON types. The output is one JSON value.
  A postcondition describes an effect in words. A separate predicate verifies
  the output. Expressions use `args` and `out`, or define positional Python
  functions `pre(x)` and `check(x, out)`. Predicates must return boolean true.
* **III-B2–3, Eq. (2)**. The analyzer constructs S = ⟨O, σ, E, β⟩. The
  operations array is the topological execution order. Data edges in `bind`
  refer to `input` or earlier IDs. `requires` names earlier prerequisites.
  A source like `{"const": "en"}` binds a task parameter. Duplicate IDs, forward
  edges and mismatched interfaces fail validation. Types are `string`, `integer`,
  `number`, `boolean`, `array`, `object`, `null`. Only integer widens to number.
  Use agent-guided steps to obtain missing observations or make semantic decisions.
* **III-B4 and Appendix B**. Before synthesis the programmer tries validated
  implementations. Independent cases fix arguments and expected values before
  code generation. Examples are checked against both the predicate and the program.
  A diagnostic drives one repair attempt, then the operation falls back to the
  agent. The retry budget and Python subset are implementation choices.
  Test fixtures must come from public inputs and observed results. Generated
  examples require review. Passing cases establish local evidence only.
* **III-C1, Eq. (3)**. Compatible atomic skill versions are ranked by
  `R(a,o) = 2|T(o) ∩ T(a)| / (|T(o)| + |T(a)|) + 0.1 u(a) + 0.05 1[active(a)]`.
  Terms are case-folded words in the capability and guidance. Utility here is
  checked successes divided by starts, initially zero. The latest invocation
  sets the active bit. Skeleton search uses lexical Dice alone.
* **III-C1, Eq. (4)**. `P_valid(a,x) = {p ∈ P(a) | Bind ∧ Pre ∧ Env ∧ Cert}`.
  Explicit references connect occurrences, implementations and source versions.
  Eligibility checks the concrete arguments, predicate, Python runtime and policy
  version, and a certificate over code, contract and fixtures. New cases trigger
  validation. A unique preferred implementation runs automatically. Ties expose
  choices to the agent. Execution rechecks eligibility before invocation.
* **III-D1–2, Eq. (5)**. `Mergeable = SameCap ∧ ∃π ∀f ∈ {I,O,pre,post,check}:
  Compat(π(fᵢ),fⱼ)`. This implementation uses a stable normalized capability
  key and positional alignment. Task constants live in bindings. Matching
  behavior and effect flags share a content-addressed operation. Different
  predicates or effects stay separate. Local repair can change a failing
  precondition, binding, guidance or program. Passing steps remain intact.
  Replacements are checked against fixtures and, for pure program repairs,
  the failed input. A subsequent run tests the new version.
* **Appendices A and C**. `metrics.py` implements score (6), RSR/EIR (7–8),
  sequence similarity, APS and EPR (9–11), and resource CV (12). It also accepts
  explicitly instrumented starts, consumption links and canonical action indices
  for PPC, CPO, CSR, PIS, PAS, GCC and model-free coverage. Supply benchmark
  outcomes independently. For fixed-bank trials use a fresh
  `with engine.evaluation() as trial:` for each task and repetition with the
  same unchanged source bank. This makes a disposable database copy. Keep
  learning seeds and within-bank repetitions separate.

## Production extensions

**State and retries.** Each call resolves `plugin_data_dir("skillcompiler")`
for the active profile. `assets.sqlite3` holds versions, certificates, execution
traces, checkpoints, effects and the append-only decision ledger. A separate
SQLite writer lock serializes execution and publication. Replaying a session's
run ID with identical inputs returns its original receipt. A checkpoint accepts
one continuation, replayable with the same value. A different session, skill,
version, or retired skill cannot resume it. Compilation can replace an unadopted
candidate. Changes to adopted skills go through the gate.

**Execution boundary.** Each worker uses isolated Python, an empty environment,
a scratch directory, an AST allowlist, a two-second default deadline, 1 MiB
requests and 64 KiB responses. POSIX data limits and a Linux address-space
limit bound memory where available. Hermes validation can flag dynamic Python
execution in `program_runner.py`. The worker permits ordinary JSON operations,
simple loops, comprehensions and selected string methods. It denies imports,
introspection, raw file access, network and process APIs. This is a restricted
interpreter running under the host account. Use OS isolation for hostile sources.

An effectful program can stage one new simple `.txt` artifact using
`write_text(name, text)` if its independent case declares an exact `writes`
map. Validation compares in-memory effects. Only a successful live check
publishes to the profile's `artifacts/` directory without overwriting. Other
external work stays agent-guided. The journal records a start before execution.
On interruption or timeout, `needs_agent` with `effect_outcome="unknown"`
requires inspection of actual state. Resume with the observed result. Never
blindly repeat an effect. External systems have no general rollback guarantee.

**Adoption.** The counterfactual gate follows the production proposal, probe,
compose and review design. It compares up to two recorded situations, prioritizing
cited evidence. Separate model calls see the prior procedure (or none) and the
candidate. The judge receives the paired replies and actual outcomes. Every
model verdict needs reasons citing completed pairs such as `S1`. Adoption needs
a cited difference. Malformed verdicts get one diagnostic re-ask, then rejection.
No relevant situation means rejection. A failed model call leaves pending work.
A textual `revise` draft is probed again, with at most two rounds per pass.
Local patches and retirements require an explicit new proposal after a revise
verdict. The ledger blocks updates and deletes through SQLite triggers. A
database owner can still replace the file.

**Hermes integration and data handling.** Skill lifecycle events index catalog
names. The post-tool hook records tool names, status and duration for the latest
waiting run. Hourly idle review, after 20 idle minutes, considers new experiences
and pending proposals. Disable it with
`plugins.entries.skillcompiler.settings.automatic_review: false`. Review may
use the configured model. Inputs, outputs, feedback and comparisons persist in
the profile and may be used in model requests. Keep secrets out of them.
Temir is optional. The plugin consumes `temir:deliberation_completed` and
`temir:outcome_evaluated` as review evidence, without automatically running
chosen actions. Hermes namespaces the emitted `skill_proposed`, `skill_adopted`,
`skill_executed` and `skill_revised` events under `skillcompiler:`.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

Tests use scripted model and Hermes doubles. They run offline with real
subprocesses and temporary SQLite databases.

## 繁體中文

**SkillCompiler** 是適用於 Hermes Agent v1.0.4 以上的獨立 MIT 外掛，支援
Python 3.11–3.14，執行時只用標準函式庫與 SQLite。設計依據為 Yang 等人的
[《Compile Away Uncertainty》](https://arxiv.org/abs/2610.39508)（arXiv:2610.39508）。
本專案沒有重現論文的基準測試成績。

將專案放在目前設定檔的 `plugins/skillcompiler/`，執行上方的驗證、診斷與啟用指令，
再重新啟動工作階段。Hermes 已使用 `/skills`，本外掛採用 `/skillc`。可用
`/skillc compile 名稱` 編譯既有技能，或透過 `skill_compile` 提供 Markdown 或型別化計畫。
`/skillc run 名稱 JSON` 會連續執行已驗證的程式步驟，不額外呼叫模型。遇到
`needs_agent` 時，依據參數、指引及輸出型別完成判斷，再於原對話使用
`/skillc resume 名稱 checkpoint JSON` 接續。

### 論文方法

- 第 III-B1 至 III-B3 節的式（1）、（2）定義六元操作契約與混合技能骨架。
  輸入只能引用任務輸入、前面步驟的結果或明確綁定的常數。重複識別碼、
  前向引用及型別不合都會被拒絕。
- 第 III-B4、III-C1 節與附錄 B 說明程式合成及重用。式（3）依詞彙 Dice
  相似度、歷史效用和啟用狀態排序，式（4）逐一檢查參數、前置條件、環境與驗證紀錄。
  同分時交由代理選擇。找不到合格程式才進行合成，驗證失敗可依診斷修正一次。
- 第 III-D 節的局部修訂保留已通過檢查的步驟。式（5）以能力和契約相容性合併操作，
  將個別任務的常數留在參數綁定。附錄 A 的式（6）至（12）見 `metrics.py`。
  附錄 C 的固定資產庫測試可使用 `engine.evaluation()` 建立一次性副本。

### 實務擴充

每個設定檔各自保存 `assets.sqlite3`。同一對話重送相同 `run_id` 與輸入會取得原收據。
技能換版或撤下後，舊檢查點失效。程式與驗證條件在受限子行程內執行，設有逾時、
輸出上限及語法檢查。寫檔案例只在記憶體內模擬，正式執行通過檢查後才可在外掛資料夾
新增一個文字檔。若回傳 `effect_outcome="unknown"`，請先查明真實結果再接續，避免重複操作。

`skill_propose` 會比較過往情境中使用和未使用候選技能的回覆，並參照實際結果。
判斷須為 `adopt`、`revise` 或 `reject`，且理由必須引用已完成的情境編號（如 S1）。
格式錯誤會重問一次。沒有對照或看不出差異就不採用。提案、對照和決策保存在只追加的紀錄中。
`/skillc review` 可手動回顧，閒置回顧也會使用已設定的模型。輸入和結果可能留存在設定檔中，
請勿放入敏感資訊。無須安裝 Temir 即可獨立運作。
