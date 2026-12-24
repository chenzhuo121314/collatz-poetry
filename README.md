# Collatz-to-Poetry Token Translator (`collatz-poetry`)

将**角谷猜想（Collatz Conjecture）**的数字轨迹直接当作 `token_id` 序列，在奇偶分流的诗意词表下执行 `decode()`，让数学里的震荡、爬升与最终坍缩直接显影为现代诗。

> 灵感呼应 OpenAI 报告 [*A Sonnet for Another Machine*](https://openai.com/index/surprising-agent-behavior-in-eim1/)：当计算过程、时序与编码本身变成机器写给彼此的十四行诗与长夜低语。

---

## 核心机制

1. **保奇偶取模映射**：使用 `token_id = x % vocab_size`（默认 `vocab_size = 256` 为偶数），既防止大数溢出（如 `n = 27` 最高升至 `9232`），又严格保持奇偶性。
2. **奇偶词性分流**：
   - **偶数 ID（下一步 `÷2` 收敛）**：沉降、微醺、夜色、水面、灯影、柔缓虚词与稀疏呼吸标点；同时将 2 的幂次链 `128 → 64 → 32 → 16 → 8` 编排为下降夜曲（`长夜 → 微醺 → 晚风 → 落 → 归`）。
   - **奇数 ID（下一步 `×3+1` 跃升）**：炽热、碎裂、转折、梦呓、心跳与微光爆发。
3. **4-2-1 吸引子锁死**：无论起点数字如何剧烈震荡，最终都会跌入 `4 → 2 → 1` 的死循环，对应词表中锁死的宿命副歌（默认 `4: "我"`, `2: "爱"`, `1: "你"`）。
4. **峰值呼吸断行**：默认在序列的局部极大值（峰值）处自动换行，并将末尾的 `4 → 2 → 1` 独立成段，保留诗歌的呼吸感。

---

## 快速运行

无需任何第三方依赖（Python 3.10+ 开箱即跑）：

```bash
# 运行经典长序列 n = 27（默认）
python3 translate.py --seed 27

# 运行短序列 n = 6
python3 translate.py --seed 6

# 指定末尾 4-2-1 副歌循环次数 & 固定宽度断行
python3 translate.py --seed 19 --loops 3 --line-break fixed --line-width 5

# 附带 LLM 轻量润色 Prompt 模板（保留原字序顺成现代诗）
python3 translate.py --seed 27 --polish-prompt
```

### 可选：`tiktoken` 盲解码对照

```bash
pip install tiktoken
python3 translate.py --seed 27 --mode tiktoken
```

---

## 自定义 4-2-1 诗眼

### 方式一：命令行临时覆盖

按 `4,2,1` 的顺序传入 3 个逗号分隔的词：

```bash
python3 translate.py --seed 6 --attractor "梦,归,夜"
python3 translate.py --seed 27 --attractor "在,长夜,醒来"
```

### 方式二：直接修改 `vocab.json`

编辑 `vocab.json` 顶部的 `attractor` 字段即可永久生效（会覆盖 `tokens` 中的对应槽位）：

```json
"attractor": {
  "4": "我",
  "2": "爱",
  "1": "你"
}
```

---

## 替换自定义词表

通过 `--vocab` 传入任意 JSON 文件：

```bash
python3 translate.py --seed 27 --vocab my_vocab.json
```

`translate.py` 兼容三种词表格式：

1. **结构化词表**（推荐，与自带 `vocab.json` 相同）：包含 `attractor` 与 `tokens` 字段。
2. **扁平字典**：`{"0": "无声", "1": "你", "2": "爱", ...}`。
3. **字符串数组**：`["无声", "你", "爱", ...]`。

> **编写提示**：建议将词表大小保持为**偶数**（如 `128` 或 `256`），以确保 `x % vocab_size` 始终保持奇偶分流；并将 `4, 2, 1` 设为你的核心诗眼。

---

## 交互式网页小游戏（《角谷诗笺》）

在线游玩（GitHub Pages）：<https://chenzhuo121314.github.io/collatz-poetry/>  
或直接用浏览器打开本地 `index.html`：

- 择一正数投入长夜起诗，支持细吟 / 微醺慢板 / 一挥而就与可选五声古琴伴吟；
- **双视图可视化**：`山海波纹`（对数海拔 + 奇偶跃迁染色 + 峰值诗眼）与 `归潮星树`（所有历史分支汇流至 `4·2·1` 根心的有机星树）；
- **星轨拾遗与十重诗境**：`1–256` 近夜星阵与云端星辰仅显影亲历过的精准数字（其余隐于夜雾），附带二百五十六韵图鉴与 10 项隐藏诗境；
- **递进启封多卷韵谱**：随着在主卷《永远的夜》中点亮近夜星阵（`1–256` 精准数）并累计掷笺，陆续启封《宋词烟雨》（60 近夜星 · 6 笺 · `君莫忘`）、《赛博夜航》（100 近夜星 · 12 笺 · `我在听`）、《星际潮汐》（140 近夜星 · 22 笺 · `星归尘`）与保奇偶洗牌的《乱笺无序》（180 近夜星 · 35 笺），同一条确定性星轨可随心换卷重译。

---

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `vocab.json` | 256 词《永远的夜 · Daughter 调优版》奇偶分流诗意词表（含 4-2-1 吸引子定义） |
| `translate.py` | 极简命令行解码器，支持自定义词表、峰值断行、`tiktoken` 盲解码与润色 Prompt |
| `index.html` | 单文件零依赖交互式网页小游戏（含双画布可视化、迷雾图鉴与递进启封韵谱） |
| `output_examples.md` | `n = 6`、`n = 19`、`n = 27` 完整序列、token_id 与解码诗作对照 |
| `README.md` | 使用方式与词表自定义说明 |
