# OnDemand-PGEI 最小实现方案(只设计,未实现)

> 枢纽对照实验。语义目标:**扫描阶段只标 logical expiry、绝不物理删除;仅当新容器 admission 导致内存不足时,才在 logically-expired 集合上用 EI-GDSF 选 victim 驱逐,不足再退回普通 GDSF。**
> 用途:隔离「logical expiry + 需求时刻 expiry-informed 驱逐」与「按压力提前主动删除」两种机制,直接检验 PGEI 增益来源。
> 上下文:2026-06-30,分支 `fix/watermark-instrumentation`。本文件不实现、不改任何现有 `.py`。

---

## A. grep 测绘的事实(逐条证据)

### 1. 物理删除全路径

所有删除都经 `_remove -> remove_from_cache -> del container[func_id]` 这一个出口:

```python
# policies/base.py:59-90  remove_from_cache(...)  —— 唯一真正执行删除的地方
:61      if reason not in {"expiry", "eviction"}:        # 只接受这两种 reason
:81      del container[func_id]                          # 唯一的物理删除语句
```
```python
# policies/dtlm_vanilla_gdsf.py
:52  def _remove(self, func_id, reason, now_ts): self.remove_from_cache(func_id, reason, now_ts)
:60      self._remove(victim, "eviction", now_ts)        # _evict_one(admission 驱逐)
:126         self._remove(func_id, "expiry", current_time)   # check_ttl,gated 分支(受压力门控)
:129         self._remove(func_id, "expiry", current_time)   # check_ttl,ungated 分支
```
```python
# policies/dtlm_ei.py
:27      self._remove(victim, "eviction", now_ts)        # _evict_one override(EI-GDSF admission 驱逐)
```
```python
# policies/dtlm_watermark.py
:76      self._remove(victim, "expiry", current_time)    # check_ttl drain(watermark 专有)
```

**reason="expiry"(扫描物理删除)共 3 处**:`dtlm_vanilla_gdsf.py:126`(gated)、`:129`(ungated)、`dtlm_watermark.py:76`(drain)。
**reason="eviction"(admission 驱逐)共 2 处**:`dtlm_vanilla_gdsf.py:60`(vanilla)、`dtlm_ei.py:27`(EI)。
PGEI(`ei_dtlm`=DTLMExpInf)的 check_ttl 是**继承**父类的(dtlm_ei.py 未 override check_ttl),所以 PGEI 的扫描物理删除发生在 `dtlm_vanilla_gdsf.py:126`。

### 2. logical-expiry marking 与 physical deletion 是否绑定

父类 check_ttl 的 gated 分支里二者**已分离**:

```python
# policies/dtlm_vanilla_gdsf.py:122-130
:122        if idle >= tau_ms:
:123            if self.physical_delete_requires_pressure:
:124                self._mark_logical_expiry(entry, current_time)      # 标记:无条件
:125                if pressure_active:
:126                    self._remove(func_id, "expiry", current_time)   # 物理删除:受 pressure_active 门控
:127                    self.ttl_reclaim_count += 1
:128            else:
:129                self._remove(func_id, "expiry", current_time)       # ungated 分支:标=删绑死
```

判定:**gated 分支下「标记」独立于「物理删除」**(标记总执行,删除仅在 `pressure_active` 时);**ungated 分支下二者绑死**(直接删、不标记)。OnDemand 要的「只标不删」在 gated 分支已具雏形,但删除路径 `:126` 仍存在。

### 3. admission 驱逐路径

```python
# policies/dtlm_vanilla_gdsf.py
:135  def on_request(self, timestamp_ms, func_id):
:136      if func_id in self.warm_pool: ... return False      # warm hit
:147      self._evict_until_fit(m_i, timestamp_ms)            # overflow → 驱逐
:149      self.warm_pool[func_id] = { ... }                   # 插入新容器
:63  def _evict_until_fit(self, needed_mb, now_ts):
:64      while self.current_memory + needed_mb > self.M and self.warm_pool:
:65          self._evict_one(now_ts)
```
EI-GDSF 在 `_evict_one` 这一层(DTLMExpInf override):
```python
# policies/dtlm_ei.py:18-28
:21      expired = [fid for fid, e in self.warm_pool.items() if e["logically_expired"]]
:22-23   if expired: victim = min(expired, key=…priority)    # 优先逐 logically-expired,GDSF 打分做 tiebreak
:24-25   else:       victim = min(self.warm_pool, key=…priority)   # 退回普通 GDSF
:27      self._remove(victim, "eviction", now_ts)
```
**OnDemand 想要的「overflow 时在 expired 上用 EI-GDSF 选 victim、不足退回普通 GDSF」=逐字就是 DTLMExpInf._evict_one。**

### 4. 四个风险点:p_deactivate=1.0 能否伪装"只标不删"

| 风险点 | 代码事实 | 影响 |
|---|---|---|
| 阈值是 `>` 还是 `>=` | `dtlm_vanilla_gdsf.py:102` `pressure_active = pressure > self.p_deactivate` —— **严格 `>`** | p_deactivate=1.0 时需 `pressure>1.0` 才删 |
| pressure 是否可能 >1 | `:101` `pressure = self.current_memory / self.M`;`_evict_until_fit`(`:64`)在 `warm_pool` 空时停止,随后插入,故当某函数 `m_i > M` 时 `current_memory = m_i > M` | **pressure 可 >1**,尤其小 M 下的大 app |
| check_ttl 内是否有不受门控的物理删除 | gated 模式(`physical_delete_requires_pressure=True`)下物理删除只有 `:126`,受 `if pressure_active` 门控;`:129` 在 ungated 分支不激活 | gated 模式无隐藏 ungated 路径 |
| marking 是否与 deletion 绑死 | 见 §2:gated 分支 marking(`:124`)独立、deletion(`:126`)受门控 | 可只标不删 |

**结论:不能靠 p_deactivate=1.0 伪装,必须单独实现 policy。**
决定性原因是第 2 行:超大函数(`m_i > M`)会把 pressure 推过 1.0,严格 `>` 在 p_deactivate=1.0 时令 `pressure_active=True` → 触发 `:126` 的物理 expiry 删除——而且泄漏点恰在**小 M 高压区**(对照实验最关心的区段)。即使忽略此边界,"只在 pressure>1.0 时删" 与 "扫描永不删" 在语义上也不等价,且依赖隐式不变量(admission 必 fit、`>` 而非 `>=`),不符合"语义纯净"。故采用专用 policy,使扫描阶段**根本不存在压力分支与删除路径**。

---

## B. 实现方案(代码留待下一步)

### 1. 推荐实现方式

- **新建 policy 类 `DTLMExpInfOnDemand`,key `ei_dtlm_ondemand`,继承 `DTLMExpInf`。**
- **理由(为何继承 DTLMExpInf 而非 DTLMVanillaGDSFPolicy)**:OnDemand 在 overflow 时要的正是 EI-GDSF 驱逐(优先逐 logically-expired、不足退回普通 GDSF),而这已由 `DTLMExpInf._evict_one`(dtlm_ei.py:18-28)实现。继承 DTLMExpInf 即可**零代码复用** EI 驱逐;若继承 DTLMVanillaGDSFPolicy 则得到 vanilla GDSF 驱逐,还要把 EI `_evict_one` 抄一遍,产生重复。
- **只 override 一个方法:`check_ttl`**(改成"只标不删")。`__init__`、`on_request`、`_evict_until_fit`、`_evict_one`、`memory_used`、`get_state` 全部继承——admission 路径与 EI 驱逐与 PGEI 完全一致。
- **不靠 p_deactivate=1.0 伪装**(§A.4 已证非严格等价且有隐藏删除路径)。OnDemand 的 check_ttl 直接不含压力分支,`p_deactivate` / `physical_delete_requires_pressure` 对它**惰性无效**(其 check_ttl 不引用这两者),冻结 kwargs 原样传入即可由继承的 `__init__`(`**_ignored_kwargs`)消化。

### 2. check_ttl 改法:override,去掉物理删除排空段

**选 override,不在父类加 scan-delete 开关。** 理由:在父类(`dtlm_vanilla_gdsf.py`)加 `scan_physical_delete` 开关属于改父类,违反"对现有策略零影响 / 只新增文件";override 在子类完成则对父类零触碰。代价是约 12 行 marking 循环的复制(因父类把 marking+条件删除写在同一方法、又不能改父类)。

拟定 override(语义=父类 check_ttl 去掉 `_begin/_end_deletion_batch` 与 `:122-132` 的物理删除分支,保留扫描间隔门 + 标记/清除 + `ttl_scan_visits` 计数):

```python
# 拟实现(尚未写入仓库),policies/dtlm_ondemand.py
def check_ttl(self, current_time):
    # 1. 扫描间隔门(与父类一致)
    if self._last_ttl_scan_ms is not None and current_time - self._last_ttl_scan_ms < self.ttl_scan_interval_ms:
        return
    self._last_ttl_scan_ms = current_time
    # 2. 仅做 logical-expiry 标记;本阶段绝不调用 _remove
    self.ttl_scan_visits += len(self.warm_pool)        # 保留埋点,与父类口径对称
    for func_id in list(self.warm_pool):
        entry = self.warm_pool[func_id]
        if current_time - entry["load_time"] < self.t_protect_ms:
            continue
        idle = current_time - entry["last_access_time"]
        tau_ms = self._get_tau(func_id, current_time)
        if idle >= tau_ms:
            self._mark_logical_expiry(entry, current_time)
        else:
            self._clear_logical_expiry(entry)
```

- **不开 deletion batch**:扫描阶段零物理删除,无 reclaim episode 可裹;admission 驱逐与其它策略一样不进 batch。结果是 OnDemand 的 `deletion_batch_stats.episode_count` 恒为 0——本身就是"扫描不删"的可验证信号。
- **不引用 `pressure` / `p_deactivate` / `physical_delete_requires_pressure`**:OnDemand 扫描无压力概念,避免 §A.4 的泄漏路径。
- (可选后续清理,非本方案必需)若日后允许微改父类,可把父类 `:114-133` 的标记段抽成 `_mark_expiry_pass(current_time)` 供父类与子类共用以消除复制——但那要改父类,**本方案不做**。

### 3. admission 驱逐复用

完全靠继承,零新增代码:`on_request`(继承)→ overflow 时 `_evict_until_fit`(继承)→ `_evict_one` 解析到 **`DTLMExpInf._evict_one`**(EI-GDSF:优先逐 logically-expired,GDSF 打分 tiebreak;expired 为空时退回全局 min priority=普通 GDSF)。"logically-expired 不足时退回普通 GDSF"由 `dtlm_ei.py:22-25` 的 if/else 天然满足。

> reason 标注的设计抉择:继承的 `_evict_one` 把 admission 驱逐记为 `reason="eviction"`(即便 victim 是 logically-expired)。**推荐保持 `reason="eviction"`**(纯继承、零风险;且 `base.py:61` 目前只允许 `{"expiry","eviction"}`,把 admission 驱逐改记 `"expiry"` 会与"expiry=扫描删除"的既有语义冲突)。于是 OnDemand 的 `reason="expiry"` 恒为 0,EI 行为体现在"`reason="eviction"` 的 victim 多为 logically-expired"。若用户坚持把需求时刻逐出的 expired victim 单独打标,则需额外 override `_evict_one` 并放宽 `base.py` 的 reason 白名单——这是改父类范畴,需另行决定,**不在最小方案内**。

### 4. 不变量保证(对现有策略零影响)

- **只新增一个文件** `policies/dtlm_ondemand.py`;类 `DTLMExpInfOnDemand(DTLMExpInf)` **只 override `check_ttl`**,不碰任何父类方法。
- 不修改 `dtlm_vanilla_gdsf.py` / `dtlm_ei.py` / `dtlm_watermark.py` / `base.py` / `engine.py` / `metrics.py`。
- 实现期对现有文件的**唯一**改动是 `runner.py` 的**新增式注册**:`import` 新类 + `POLICY_MAP["ei_dtlm_ondemand"] = DTLMExpInfOnDemand`(加一行 key,不改任何既有 key→类映射)。这不改变任何现有 policy 的行为。
- 因父类零触碰,`ei_dtlm` / `dtlm` / `dtlm_vanilla_gdsf` / `ei_dtlm_watermark` 跑出的结果应 byte 不变(验收 §B.6 第 3 条)。

### 5. 语义—支持—位置—风险表

| OnDemand 语义要求 | 现有代码支持方式 | 需新增/override 的位置 | 风险 |
|---|---|---|---|
| 扫描只标 logical expiry | 父类 `:124` `_mark_logical_expiry` 已无条件标记 | 子类 override `check_ttl`,保留标记段 | 复制父类标记循环(不能改父类引入开关) |
| 扫描绝不物理删除 | 父类删除集中在 `:126`(gated) | 子类 `check_ttl` 完全不含 `_remove`/压力分支 | 必须确保子类不残留任何删除调用;`deletion_batch` 也不开 |
| overflow 才在 expired 上 EI-GDSF 驱逐 | `DTLMExpInf._evict_one`(dtlm_ei.py:21-23) | 纯继承,无新增 | 无 |
| expired 不足退回普通 GDSF | `dtlm_ei.py:24-25` else 分支 | 纯继承,无新增 | 无 |
| 不靠 p_deactivate=1.0 伪装 | —— | 子类 check_ttl 无压力概念 | 见 §A.4:超大函数 pressure>1 泄漏(本方案通过移除删除路径规避) |
| 对现有策略零影响 | 继承 + 新文件 | 仅 `runner.py` 新增式注册一行 | 注册行写错 key 会影响 POLICY_MAP 查找(实现期核对) |

### 6. 验收方案(供下一步实现用,本步不执行)

实现后应跑并断言:
1. **扫描不物理删除**:任一会触发 TTL 标记的合成场景下,OnDemand 的 `deletion_log` 中 `reason="expiry"` 条数 **== 0**(强于"低压力为 0":OnDemand 永远为 0);且 `deletion_batch_stats.episode_count == 0`。
2. **只在 admission overflow 时出现驱逐**:
   - 低压力(admission 从不 overflow)合成场景 → `deletion_log` **完全为空**(无 expiry、无 eviction)。
   - 高压力(admission 持续 overflow)合成场景 → 只出现 `reason="eviction"` 条目,`eviction_count > 0`;且这些 eviction 的发生时刻与 `on_request` 调用对齐(非分钟边界扫描时刻)。
3. **EI 偏好生效**:构造同时含 logically-expired 与 fresh 容器、且 overflow 的场景,断言被逐 victim 优先来自 logically-expired 集合(对照 `DTLMExpInf` 在同场景的 `_evict_one` 选择;OnDemand 的 admission 驱逐应与 PGEI 一致,差异只应来自"扫描期 PGEI 会提前删、OnDemand 不删")。
4. **父类结果 byte 不变**:`git diff` 仅显示新增 `policies/dtlm_ondemand.py` + `runner.py` 一行注册;重跑 `ei_dtlm` / `dtlm_vanilla_gdsf` / `ei_dtlm_watermark` 某一 M,与改动前结果 JSON 逐字节一致。
5. **与 PGEI 的语义对照可读**:同一主 workload 下,OnDemand 与 PGEI 的差异应集中体现在 `ttl_reclaim_count`(OnDemand 恒 0)与扫描期删除,而 admission 驱逐计数/victim 选择逻辑同源。

### 7. 风险标注(实现时必须处理)

- **R1(§A.4 第 2 行,最高优先)**:pressure 可 >1(`m_i > M` 的超大函数)。本方案靠"子类 check_ttl 无任何删除路径"从根上规避;实现时**务必确认 override 后的 check_ttl 不残留对 `pressure`/`_remove` 的任何引用**,否则风险复活。
- **R2(reason 标注)**:OnDemand 的 `reason="expiry"` 恒为 0,需求时刻逐出的 expired victim 记为 `reason="eviction"`。验收与论文叙述须按此口径解读;若要单独标 "on-demand expiry eviction",属改父类 + 放宽 `base.py:61` 白名单的额外决定,默认不做。
- **R3(标记循环复制)**:子类 check_ttl 复制了父类标记逻辑。父类标记规则若日后变更(tau 计算、t_protect 语义等),子类需同步;实现时在子类注释中标明"语义对齐 dtlm_vanilla_gdsf.py check_ttl 标记段"。
- **R4(注册式改动)**:`runner.py` 新增 `POLICY_MAP` 一行是对现有文件的唯一触碰,须确认是纯新增、不动既有映射;Block 的"不改现有 .py"约束在实现步放开到"仅此一行新增式注册"。

---

> 以上方案每条均附 §A 的代码证据,结论待用户复核。本步只产出 `docs/ondemand_design.md`,未实现、未改任何现有 `.py`。
