# A5 QSFA 临时交接说明

接手人只需在 Ascend 950（arch35 / 3510）验证独立 QSFA，并把结论、失败最小复现、原始计时和路径证据交回。这个目录只存在于交接提交，不进入正式 PR。请先读完再执行，尤其留意设备占用和两个包的隔离。

- 正式分支 `port/qsfa`，候选 `2b7f7b4f1b0e7eb7155c4164402195d4c027c802`。对照 `c80ddd5a04ecabf4fc46a15b8dc841dd6f4c58d3`。若后续有修复，请记录实际复测 SHA。
- 范围仅限 QSFA 单算子。禁止跑模型、全量套件或多卡通信。SGLang 主仓不改。普通 RoPE64 在现有框架仍走 torch_npu，下面模式 3 由脚本显式调用。DCP 指单卡模拟局部计算和双分片的 CPU 合并。
- 先查 `npu-smi info` 的物理板卡、芯片和可见 ID 映射。每个 NPU 进程前连续三次确认目标卡无其他进程、计算单元空闲，间隔 2 秒。可用 `npu-smi info -t usages -i <板号> -c <芯片号>` 辅助核对。映射不清、占用或无权限就停止设备实验，记录阻塞。不要结束他人进程。脚本检查单卡可见和设备架构，`--idle-checked` 只记录人工确认，不会自动判断共享卡是否空闲。
- 不装进全局环境。原始数据和 wheel 存在仓外。不要把实验或本目录移入 tests，不要把结果提交到代码仓。

## 1. 检出与隔离构建

拿到 bundle 时，在自己的工作目录执行 `git clone -b handoff/qsfa-a5 QSFA-A5.bundle sgl-kernel-npu`，进入仓库根目录。已有交接工作区就从这里开始。先加载该 A5 环境匹配的 CANN 和 PyTorch/torch_npu，确认有足够磁盘空间。两个 wheel 可能同名，按路径隔离。

```bash
set -euo pipefail
H="$PWD/qsfa_a5_handoff"
W=$(mktemp -d "$HOME/qsfa-a5.XXXXXXXX")
echo "$W"
git worktree add --detach "$W/base" c80ddd5a04ecabf4fc46a15b8dc841dd6f4c58d3
git worktree add --detach "$W/port" 2b7f7b4f1b0e7eb7155c4164402195d4c027c802
(cd "$W/base" && python setup.py --arch-version 3510 --ops sparse_flash_attention --without-third-party -j 4) >"$W/build-old.log" 2>&1
(cd "$W/port" && python setup.py --arch-version 3510 --ops sparse_flash_attention,kv_quant_sparse_flash_attention --without-third-party -j 4) >"$W/build-new.log" 2>&1
python -m pip install --no-index --no-deps --target "$W/old" "$W/base"/output/sgl_kernel_npu*.whl
python -m pip install --no-index --no-deps --target "$W/new" "$W/port"/output/sgl_kernel_npu*.whl
sha256sum "$W"/{base,port}/output/*.whl > "$W/wheels.sha256"
cd "$W"
python "$H/run.py" list --suite all > matrix.txt
python "$H/run.py" cpu --suite smoke --out cpu-smoke
```

检查两个构建日志和各次 env.json 的实际包路径、schema、动态库、OPP 路径。另存 CANN、驱动、固件、设备型号、LD_LIBRARY_PATH 及空闲检查结果。不要加载之前的自定义 OPP 或 vLLM 二进制。新包应命中 SglKvQuantSparseFlashAttention，旧包是 SglSparseFlashAttention。若 trace 只显示匿名或内联 kernel，结合生成的 op manifest 核对。不能仅凭输出一致证明分发正确。

## 2. 分步执行

在确认空闲后设置 `export ASCEND_RT_VISIBLE_DEVICES=<一个可见设备的数字 ID>`。每次确认后单独执行一条 run_op，不要把整段串成无人值守任务。脚本拒绝多设备、非 3510、新旧 schema 混用和已有的输出目录。每个进程仅加载一个包。

```bash
run_op() {
    local engine="$1" label="$2"
    shift 2
    PYTHONPATH="$W/$engine" python "$H/run.py" "$engine" \
        --package "$W/$engine" --idle-checked "$ASCEND_RT_VISIBLE_DEVICES" \
        --out "$W/$label" "$@"
}
```

1. 新版冒烟，执行 `run_op new smoke-new --suite smoke --graph`。先检查错误、空行和重放。
2. 旧版对照，执行 `run_op old old-all --suite all --graph --time`。旧版只覆盖 FP8、1～64 或 128 头。模式 3 先在 CPU 去掉未来位置，再交给旧版模式 0，过滤时间不计入旧版。无旧版对应能力的组合标为 not-applicable。
3. 候选，执行 `run_op new new-all --suite all --graph --time`。脚本遇到首个异常就写失败记录并停止。修复后用新目录重跑，不能用失败目录拼出通过结论。
4. 汇总，执行 `python "$H/summarize.py" "$W/old-all" "$W/new-all" "$W/a5.csv"`。退出码 2 表示缺项、波动或性能回退，需要逐行排查。即使退出码 0 也必须补齐路径证据和环境信息。
5. 单例复测，例如 `run_op new retry1 --case edge-fp8-r0-h12-m3-s1 --graph`。复测性能加 `--time`，反向顺序重跑同 case 的两个进程，换目录保留前一轮。
6. 可选内置基线，确认该卡空闲后执行 `python "$H/run.py" builtin --case chunk-fp8-r64-h64-m3-s0 --graph --time --idle-checked "$ASCEND_RT_VISIBLE_DEVICES" --out "$W/builtin-chunk"`。同法试 NoPE。若安装版本不支持该 dtype、布局或参数，保留报错并标 N/A，不要用隐式补零、替代实现或关闭统计量伪造 DCP 性能。内置对照不影响新旧 SGL 的必测范围。

## 3. 114 组用例与预期

固定 BF16 Q、512 维 latent、1 个 KV 头、K=2048、4 个 FP32 scale、粒度 128、scale_value=1/16。FP8 为 E4M3FN 的 uint8 字节视图，INT8 为 int8。NoPE 528B，RoPE64 656B，分别从字节 512、640 读取 scale。没有公开 HIFLOAT8 绑定，不纳入覆盖声明。所有单例名由 list 输出，s0/s1 表示关闭/开启统计量。

| 组 | 数量 | 核对内容 |
|---|---:|---|
| edge | 16 | 两种 dtype × 两种 RoPE × 模式 0/3 × 统计开关。Q 长 [3,1]，KV [260,129]，逆序页表。首行 [0,128,257,258,259] 在模式 0 全可见，模式 3 只留前三个。包含全空、尾部填充和跨页。 |
| tail | 24 | H 为 1/8/32/64/96/128。依次无历史、有历史全 -1、有效 1/127/128/129/2048。核对极短行、整块和最后一个非整块。 |
| merge | 8 | H64/128，每个逻辑 rank 单独执行模式 0。使用同一 Q 和不同 KV，选择数为 1024+1024、1792+256、0+2048、2048+0、1+2047、0+0，包含零历史。 |
| split | 8 | H64 与 128、模式 3、有未来位置尾缀，验证 split-G 开关和关闭统计量时的截断。 |
| page / budget | 6 | 页大小 16/96/128/1024，表宽 57344/57345。检验地址预计算边界。 |
| 性能 | 52 | 每个 dtype × RoPE 组合各 13 形状。普通 decode B1/32/128、H8、verify 16×4、chunk 1026 行、expanded 1040 行。DCP B1/32/128、verify 展开 64 行、偏斜 1792、H128。chunk 的 Q 长为 [257,256,257,256]，和 expanded 一样使用 128K KV。 |

## 4. 验收门槛

- 新版全部 114 项得到有效结果。CPU 独立解包，FP32 反量化后先舍入 BF16，再用 FP32 算参考。输出形状和 dtype 必须匹配、有限，逐元素满足 `abs(y-ref) <= atol + rtol * abs(ref)`。BF16 attention 和双分片合并用 0.02/0.03，FP32 max、sum 用 0.02/0.02。保存最坏误差。新算子空行输出和统计量严格为 0。关闭统计量返回两个空 FP32 Tensor。
- 图重放必须与 eager 逐元素完全相等。固定地址把首个有效行改成全 -1，重放并对照重新执行，再恢复索引验证无旧值残留。模式 0 默认调用与显式 0 的抽查也要一致。
- 合并按 max + log(sum) 取得 LSE，针对全空单独置零。两次局部输出按 LSE 权重合并，对照全部有效 KV 一次性 softmax。只证明局部计算和合并数学语义，不宣称真实多卡通过。
- 每个性能形状分别记录 eager 和图重放。每轮预热 20 次、100 次 NPU 事件计时、3 轮，报告每轮 p50、p95 的中位数。包括调用内的 Q 拼接和设备工作，排除造数、CPU 对照、图捕获和通信。保留峰值分配字节数。两版原始输入哈希必须一致（旧版模式 3 的预过滤在计算哈希之后执行）。旧算子不支持的 INT8 只报绝对值，不能声称相对提速。
- 此次建议的性能门槛为同一设备同形状 p50 增幅不超过 3%，p95 不超过 5%。三轮 p50 极差除以中位数超过 5% 时标 REPEAT。超限用相反顺序复测，保留两轮数据，仍超限则列为回退或未决。不要用其他形状的平均值抵消。精度失败、崩溃、加载错误、缺项、未解释的回退都不能签收。

## 5. 必须单独核实的 A5 路径

矩阵的 expected_precompute 仅由输入推导，实际命中字段刻意留空。K=2048 时预算为向上对齐到 512B 的表宽字节数加 24576B，须不超过 248 KiB。候选应有 22 组符合预计算条件，其余 92 组走直接读取。

- 模式 0、FP8 RoPE64、非二次幂页、RoPE64 且 H>64 不命中。模式 3 下 FP8 NoPE、INT8 NoPE 和 H64 的 INT8 RoPE64，在页大小及预算满足时命中。57344 列恰好命中，57345 列超预算。
- 保留普通和 DCP 的单算子 profiler 证据，确认均走新算子。核对 `op_host/sgl_kv_quant_sparse_flash_attention_tiling.cpp` 的 PhysicalAddressTableBytes 增量，命中时为 T×K×8 字节。再核对 `op_kernel/sgl_kv_quant_sparse_flash_attention.cpp` 中 DispatchKernelDtype310Impl 最后一个模板参数，或设备侧 GetRealS2Addr 的执行证据。
- profiler 若不能区分同一 kernel 的内部分支，在另一个临时 worktree 的调试构建中用 CANN 支持的单核调试打印或断点记录上述判断。至少覆盖两种模式、两种 dtype、两种 RoPE、H64/128、page96/128、两个预算边界。把每组实际结果和证据文件路径填写到 a5.csv 的 observed_precompute、evidence 列。未采到证据写 UNVERIFIED，不能用预计值代填。调试包的计时不得纳入性能结论。

## 6. 回传与清理

回传 A5 环境、两个 SHA、wheel 哈希、构建和运行日志、a5.csv、原始 JSON、代表性 trace、最差精度误差和回退 case。按普通 / DCP、RoPE0 / 64、FP8 / INT8、eager / graph 分列，结论写 PASS、FAIL 或 BLOCKED。对失败项给出可直接重放的 case 命令。把 PR 可用的摘要另存仓外，再清理临时交接。

- 只读验证完毕，回到仓库根目录，确认两个构建 worktree 无用户改动后，用 `git worktree remove "$W/base"` 和 `git worktree remove "$W/port"` 移除临时构建树。不要强制清理有改动的工作区。保留原始结果供复核。
- 正式分支 port/qsfa 从未包含本目录。用 bundle 检出后可直接 `git switch -c port/qsfa --track origin/port/qsfa`，若本地已存在则 `git switch port/qsfa`。如需保留交接分支的后续修复，单独 cherry-pick 修复提交到正式分支，或在交接分支执行 `git revert <仅增加本目录的提交>`。不要把交接提交并入 PR，不要删除正式代码或原有测试。删除旧 SFA 内部的量化实现需另行评估。
