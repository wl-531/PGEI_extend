# Trace + 引擎能力探查:duration-aware bounded multi-instance

> 纯只读查证。目标:判定当前 trace 数据与仿真引擎能否支持「每函数最多 K 个并发 warm 实例 / 用调用时长判 busy-idle / 并发到达时创建新实例」。**不实现、不改引擎。**
> 探查日期上下文:2026-06-30,分支 `fix/watermark-instrumentation`。

---

## 第 1 层 — 预处理与数据形态

### 1. 预处理脚本与原始文件

- 预处理脚本:`data_loader.py`(被 `runner.py::prepare_data` 调用)。
- 原始文件目录:`config.py:5` → `TRACE_DIR = r"D:\data\Azure Functions Trace"`。
- 读取的原始文件:
  - `load_memory`(`data_loader.py:39-52`):`app_memory_percentiles.anon.d{dd}.csv`,只取 `usecols=["HashApp","AverageAllocatedMb"]`,按 `HashApp` 求均值 → `m_mb`(app 级平均内存)。
  - `load_invocations_for_apps`(`:55-72`):`invocations_per_function_md.anon.d{dd}.csv`,分块读、按抽样 app 过滤,保留 function-day 行。
  - `load_triggers`(`:75-81`):只取 d01 的 `HashApp/HashFunction/Trigger` 去重。
- 过滤/排序/聚合关键片段——**喂给引擎的事件流在 `build_request_stream` 里从分钟列计数重建**:

```python
# data_loader.py:113-149 (build_request_stream)
minute_cols = [str(i) for i in range(1, 1441)]          # 1440 个分钟列
...
for mc in minute_cols:
    count = int(row[mc]) if mc in row.index and pd.notna(row[mc]) else 0
    if count <= 0:
        continue
    minute_idx = int(mc) - 1
    base_ms = (day - 1) * 86400000 + minute_idx * 60000  # 分钟边界
    if count == 1:
        events.append((base_ms, func_id, app_id, m_i))   # 整分钟点
    else:
        offsets = np.sort(rng.uniform(0, 60000, size=count)).astype(int)  # 分钟内随机偏移(合成)
        for off in offsets:
            events.append((base_ms + off, func_id, app_id, m_i))
events.sort(key=lambda x: x[0])
```

### 2. 喂给引擎的数据结构

- 类型:内存中的 `list of tuple`,每元素 **4 字段** `(timestamp_ms, func_id, app_id, m_mb)`(`data_loader.py:114` docstring + `:139/:144` append;`runner.py:71/82` 存入 `data["stream"]`;`engine.py:8` 解包 `for i, (ts, func_id, app_id, m_mb) in enumerate(request_stream)`)。
- `functions_info[fid] = {"m_i": ..., "c_i": ...}`(`runner.py:68`),**只有内存与 cold-start cost,无时长**。
- **每行是「一次调用 invocation-level」还是「时间桶聚合计数」?**
  - **源头是分钟桶聚合计数**:原始 `invocations_per_function_md` 每行 = 一个 (owner, app, function),后接 1440 个分钟列,每列是该分钟的调用次数(见第 3 节样本)。
  - 预处理把每个 count **展开成 count 个离散事件**(`:138-144`)。所以喂给引擎的是「逐次调用的离散事件」,但 **分钟内的具体到达时刻是合成的**(count==1 落在整分钟边界;count>1 用 `rng.uniform(0,60000)` 随机散布)。
  - 证据指向:离散调用事件 ✓,但**真实的分钟内到达时序不存在**——只有每分钟计数。

### 3. timestamp 粒度

- 字段:事件元组第 0 位 `timestamp_ms`,单位毫秒。
- **真实分辨率 = 1 分钟**。依据:`base_ms = (day-1)*86400000 + minute_idx*60000`(`:137`)只对齐到分钟;只有同分钟多次调用才用随机偏移补出毫秒值(`:142`,合成值,非真实)。
- 原始文件佐证:`invocations_per_function_md.anon.d01.csv` 表头共 **1444 列** = `HashOwner | HashApp | HashFunction | Trigger | 1 | 2 | … | 1438 | 1439 | 1440`,即每函数 1440 个分钟桶计数。样本数据行字段数也是 1444,前 6 字段 = `<hashowner> | <hashapp> | <hashfunction> | http | 0 | 0`(前两分钟计数为 0)。
- 判定:**跨分钟时序真实可用;分钟内(< 60s)时序为合成,不可作为真实并发重叠依据**。

### 4. duration 字段

- **预处理后喂给引擎的数据不含调用时长**。证据:事件元组只有 4 字段(无 duration);`functions_info` 只有 `m_i/c_i`;全仓 grep `duration|exec_time|execution_time|service_time|elapsed_ms` 在 `.py` 源码中**零命中**(唯一 `runtime_seconds` 是仿真墙钟耗时 `time.time()-t0`,见 `runner.py:354,364`,与调用执行时长无关)。
- **但原始 trace 含 per-function 时长统计文件**(当前 `data_loader.py` 从未加载):
  - 文件:`function_durations_percentiles.anon.d01-d14.csv`(各约 12 MB,D 盘齐全)。
  - 表头 **14 列**:`HashOwner | HashApp | HashFunction | Average | Count | Minimum | Maximum | percentile_Average_0 | _1 | _25 | _50 | _75 | _99 | _100`。
  - 样本行前 10 字段:`<hash> | <hash> | <hash> | 100 | 2880 | 0.0 | 2595.0 | 0 | 0 | 0`,即 Average=100、Count=2880、Minimum=0.0、Maximum=2595.0。
  - **形态:per-function 每天的聚合时长统计(均值/计数/极值/百分位),非 per-invocation 实际时长**。无法对应到具体某次调用。
  - 单位:Azure 2019 数据集文档标注为**毫秒(ms)**(此处依据数据集说明,建议复核;样本量级 Average=100、Max=2595 与 ms 一致)。
  - 全局 min/p50/p95/max:未逐文件统计(非判定必需);如需,可对 `Average`/百分位列做一次只读 `describe`。

### 5. 内存字段

- 来源:`app_memory_percentiles` 的 `AverageAllocatedMb`,按 `HashApp` 求均值得 `m_mb`(`data_loader.py:46-50`),写入事件元组第 3 位与 `functions_info[fid]["m_i"]`(`runner.py:68`)。
- 确认是 app 级真实分配内存(MB)。

### 6. 函数标识粒度

- 每事件保留 `func_id = HashFunction` 与 `app_id = HashApp`(`data_loader.py:126-127,139/144`)。
- `Trigger` 在 `load_triggers` 读出并并入 `func_info_df`(`runner.py:58,62`),但**未进入事件元组**(事件只有 4 字段)。
- 同一函数的多次调用是**多个独立事件**(count 展开)。**能区分同一函数的多次调用**——建实例池的前提满足。

### 7. 原始 trace 是否保留

- **完整保留**在 `D:\data\Azure Functions Trace`:
  - `invocations_per_function_md.anon.d01-d14.csv`(各约 113-152 MB)
  - `app_memory_percentiles.anon.d01-d12.csv`
  - `function_durations_percentiles.anon.d01-d14.csv`(时长统计,当前未用)
  - 还有原始打包 `azurefunctions-dataset2019.tar.xz`(约 143 MB)。
- 关于「丢失 invocation-level 信息能否重新预处理恢复」:
  - **可恢复的**:per-function 时长分布(从 durations 文件加载即可,无需改源 trace)。
  - **不可恢复的**:真实的分钟内到达时刻——Azure 2019 本身就是**分钟桶计数**,从未记录 per-invocation 时间戳。重新预处理也拿不到真实 sub-minute 时序;只能继续用某种到达模型(现状为分钟内 uniform 合成)。

---

## 第 2 层 — 引擎如何消费时间与调用

### 8. 主循环时间推进

```python
# engine.py:1-12
def simulate(policy, request_stream, warmup_end_ms=None):
    next_ttl_check_time = 60000
    for i, (ts, func_id, app_id, m_mb) in enumerate(request_stream):
        while ts >= next_ttl_check_time:
            policy.check_ttl(next_ttl_check_time)            # TTL 扫描严格按 60000ms 网格
            policy.record_utilization_sample(next_ttl_check_time)
            next_ttl_check_time += 60000
        ...
        is_cold = policy.on_request(ts, func_id)             # 请求按事件自身 ms ts 处理
```

- **请求处理**:按事件自身 `ts`(毫秒)逐个前向消费,机制上可达 sub-minute(若 ts 真实)。
- **周期机制**:唯一的周期动作是 `check_ttl`/`record_utilization_sample`,**严格 1 分钟网格**(`next_ttl_check_time += 60000`)。
- **无完成事件 / 无事件队列**:循环只遍历到达事件,没有「实例在 ts+duration 释放」这类完成事件,因此当前无法表达「占用一段时间」。

### 9. 是否建模并发/busy/duration

- **无**。全仓 grep `busy|in_flight|concurren|n_instance|num_instance|instance_pool|active_instance|service_time` 在 `.py` 源码中**零命中**。
- 代码中不存在「实例 busy 状态」「请求时长占用」「每函数多实例」任一概念。

### 10. 同一函数多次调用的当前处理

```python
# policies/dtlm_vanilla_gdsf.py:135-163 (on_request)
def on_request(self, timestamp_ms, func_id):
    if func_id in self.warm_pool:          # 命中同一个 warm 容器
        entry = self.warm_pool[func_id]
        self._clear_logical_expiry(entry)
        entry["last_access_time"] = timestamp_ms   # 刷新 last-access
        entry["freq"] += 1
        entry["recent_calls"].append(timestamp_ms)
        entry["priority"] = self._gdsf_priority(func_id)
        return False                        # warm hit,不冷启
    ...                                     # miss → evict_until_fit + 插入唯一容器
    self.warm_pool[func_id] = { ... }
    return True
```

- `warm_pool` 以 `func_id` 为键,**每函数恰好一个 entry**。重复调用只是覆盖/刷新这同一个容器的 last-access 与 freq,**不区分是否时间上重叠**,也不会创建第二个实例。
- 改造难度直接结论:多实例需把「每函数单容器」改成「每函数实例池(≤K)」,并新增 busy/free 跟踪——属于引擎+策略容器结构的实质改动。

---

## 能力矩阵

| duration-aware bounded multi-instance 需要 | 现状(证据指向) | 缺口 |
|---|---|---|
| invocation-level 记录 | 引擎逐次调用消费离散事件(`engine.py:8`,count 展开自 `data_loader.py:138-144`);但源头是分钟桶计数 | 离散事件有;真实「单次调用」边界在分钟内不存在(合成) |
| 调用 timestamp 且粒度足够 | 真实分辨率 1 分钟(`base_ms` 仅对齐分钟,`:137`);分钟内 ms 为 `rng.uniform` 合成(`:142`) | 分钟内并发重叠判断只能基于**合成**到达时刻 |
| 每次调用 duration | 预处理后**完全没有**(4 元组无 duration;grep 零命中) | 缺。但原始 `function_durations_percentiles` 提供 per-function 聚合时长(Average/Min/Max/百分位,ms) |
| 函数标识可区分多次调用 | `func_id=HashFunction`、`app_id=HashApp` 每事件保留(`:126-127`),多次调用是多事件 | **无缺口** |
| 引擎时间分辨率足够细 | 请求按 ms `ts` 处理(机制够细);但 TTL/采样固定 1 分钟网格(`engine.py:5,12`) | 周期机制是分钟级;且**无完成事件机制** |
| (现有)并发 busy 建模 | **无任何 busy/instance/concurrency 概念**(grep 零命中);每函数单容器(`on_request:136`) | 需从零新增实例池 + busy-until 跟踪 |

---

## 总判（可叠加）

落入 **乙 + 丁,并带一个 丙 的子限制**,**不是甲**(数据不能原样直接用):

- **乙(有逐次调用事件但无 duration → 需合成 duration 分布):成立,且为主要数据工作。** 预处理产物无时长,但原始 `function_durations_percentiles.anon.dXX.csv` 含 per-function 时长统计(Average/Min/Max/百分位,ms 量级)。可加载该文件,为每个函数按其分布**采样合成 per-call duration**。注意得到的是「按函数分布采样」,非「该次调用的真实时长」。
- **丁(引擎层面限制 → 需引擎改造):成立,但根因不是分钟分辨率本身,而是「完全没有 busy/实例概念、也没有完成事件」。** 请求处理本可按 ms 推进;真正缺的是实例池(每函数 ≤K)+ 每实例 busy-until 时间 + 到达时按是否有空闲实例决定复用/新建/冷启。这是引擎 + 策略容器结构的实质改动。
- **丙 的子限制(原始也拿不到的部分):仅限「真实分钟内到达时刻」。** Azure 2019 trace 本质是分钟桶计数,从未记录 per-invocation 时间戳;重新预处理也无法恢复真实 sub-minute 时序。因此**分钟内的并发重叠判定本质上依赖到达模型假设**(现状为分钟内 uniform 合成)。若函数时长普遍 ≪ 60s 且并发主要发生在分钟内,这一限制对结论影响最大,需在设计中显式声明为假设。

**判定要点:** 函数标识维度完全 OK;duration 维度靠加载原始 durations 文件 + 按函数分布采样补齐(乙);引擎维度需新增实例池与 busy 跟踪(丁);唯一真受限的是分钟内真实到达时序(丙子限制,数据集固有,不可恢复)。整体**可行但非平凡**,且分钟内并发的真实性受 trace 固有粒度限制——这是设计阶段必须显式承认的前提,而非可通过重新预处理消除的工程缺口。

> 以上每条结论均附代码片段/字段名/样本值,结论待用户复核。本探查未创建/修改 `docs/trace_capability_probe.md` 以外任何文件。
