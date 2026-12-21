# Dual audit-pool subtraction — final local candidate source audit

**结论：c6c7b694的选定HKV dual服务路径没有调用CUDA async workspace；observer的size()明确会调用它。原≤32MiB扣除有源级依据，但尚不能无条件准入：须确认实际PyTorch native allocator，并在新进程观察pool增长确实始于observer。** 当前冻结driver未强制/记录该allocator条件，现有before/after两点也不能独立归因。无需新增产品API或重定义物理峰值预算；尚未运行GPU，runtime N=0。

范围：core所有引用均来自只读git对象 `c6c7b694f88f1636365f1814ba409fd9ce9f23f3`，不依赖可变工作树；driver引用均相对 `unified-validation/driver/`。仅写本报告，没有代码编辑、构建、GPU、remote、资源或Agent Manager操作。以下结论仅适用于该冻结driver的dual/dual-pinned、standalone、array-audit、无common_condition、无io_by_cpu、默认关闭cuco flags的配置。

## 1. 两个不同的“pool”不可混用

- PyTorch native caching allocator的缓存，已经由原预算项torch_peak_reserved计费；它不是epoch_pool_state读取的CUDA default async mempool。
- epoch_pool_state只读取device0的default mempool的reserved-current、used-current、reserved-high，不提供调用来源或分配次数（epoch_bridge.cu:190–200）。本审计要求实际服务也在逻辑device0、没有把current CUDA pool替换成其他pool。
- 原公式为 `charge=max(TorchPeak + CountAllocator.DeviceCurrent + CUDA_pool.high - audit_pool + 2MiB, setupTorchPeak+2MiB)`；dual才允许audit_pool=CUDA_pool.high且≤32MiB，其余后端为0（check_budget.py:4–21）。扣除pool.high后，CountAllocator记录的实际workspace请求字节仍在DeviceCurrent中；不能解释为所有observer存储都免费。

## 2. 选定dual服务的闭合调用图

| 路径 | 冻结源证据 | 对CUDA default async pool的结论 |
|---|---|---|
| EpochCache构造 | epoch_bridge.cu:15–28：init=max、dim32、MEMORY_MODE、api_lock=true；core merlin_hashtable.cuh:1028–1048、:1102–1105强制fixed dual并关闭auto-rehash | 不会因自动扩容调用size/load-factor路径 |
| Table/锁构造 | core merlin_hashtable.cuh:1093–1125；core_kernels.cuh:328–381通过allocator.alloc建立表；group_lock.cuh:63–74用普通cudaMalloc建锁计数器 | HKV初始化选定路径没有cudaMallocAsync |
| HKV MemoryPool构造 | core memory_pool.cuh:336–349仅保留host容器并创建events；首次buffer分配在:485–522的get_raw | “构造了dev_mem_pool对象”不等于已经向CUDA async pool请求内存 |
| epoch_readthrough | epoch_bridge.cu:114–128；dual跳过assign_scores，依次find→gather_missing→insert_or_assign(cache.dual=true)→device sync；gather_missing为hkv_bridge.cu:42–46直接kernel | 没有workspace/size/export调用 |
| dual find | core merlin_hashtable.cuh:2507–2525先保留原reader锁，然后MEMORY_MODE selector launch并return；dual_bucket_lookup.cuh:686–721仅直接launch | 不到后面的generic sorting/workspace分支，也不到cuco低负载find |
| dual upsert | core merlin_hashtable.cuh:1232–1234的while由reach_max_capacity_=true短路；:1246–1262的MEMORY_MODE分支调用selector后return；dual_bucket_upsert.cuh:742–761只计算shared-memory大小并launch | 不到:1265之后的load-factor选择或workspace路径；动态shared memory不是CUDA async mempool分配 |
| API锁helpers | core group_lock.cuh:34–38创建thread-local stream，:91–175只launch/sync计数器锁kernel；计数器普通cudaMalloc见:63–70 | 无async workspace申请；保留这些锁，不以去锁取得池归因 |

普通Device分配最终为core allocator.cuh:65–76的cudaMalloc；只有alloc_async在:81–89调用cudaMallocAsync。driver CountAllocator分别override二者并记录请求（hkv_bridge.cu:24–39）。上述dual service selector及其kernel不调用allocator/new device buffers；不存在“短路后仍会计算fast_load_factor”的C++求值路径。

io_by_cpu默认false（core merlin_hashtable.cuh:122），driver没有开启；其payload workspace helpers不在选定路径。driver的candidate option赋值仅编入独立core_optin模块，dual/dual-pinned加载普通core模块；源中的两cuco options均默认false（:138–141）。

## 3. Observer是明确的async申请来源

epoch_metadata_host（epoch_bridge.cu:141–155）依次：

1. prepare_audit建立mapped pinned key/score数组及8字节Device计数器，均通过普通alloc（:35–46），不是alloc_async。
2. for_each直接launch traverse kernel（core merlin_hashtable.cuh:3504–3538）；callback只向提供的mapped buffers写metadata，没有pool申请。
3. 调用table.size()核对导出count（epoch_bridge.cu:152）。core merlin_hashtable.cuh:3564–3574先查询CUB reduction storage，再调用dev_mem_pool.get_workspace。
4. get_workspace→get_raw→DeviceAllocator.alloc→CountAllocator.alloc_async→DefaultAllocator.cudaMallocAsync：core memory_pool.cuh:295–301、:519–522、:121–126；driver hkv_bridge.cu:29；core allocator.cuh:84。

这证明size()是observer内明确的async分配源；不能把pool归因笼统写成for_each本身。固定dual容量使size的reduction规模不随请求分布变化；pool可保留或复用buffer，故后续service前后的high不增长也不能单凭计数器证明“没有调用”。这里需要调用图一起支撑。

export/size/empty/load_factor或启用common_condition的其他API可能触达workspace，但不属于选定计时服务；不能把“此driver选定dual服务无async申请”推广成“HKV所有dual API不用pool”。

## 4. Torch.unique与外部carrier的条件证明

driver在服务内使用int64一维torch.unique(sorted=True, return_inverse=True)，然后inverse/index_select和score tensor操作（compare_hkv.py:278–292）。PyTorch **v2.7.0**源码 `_unique2_cuda` 路由到UniqueCub；该路径的tensor和sort/scan/unique临时存储走PyTorch CUDACachingAllocator，而不是直接调用CUDA default pool。参见 [Unique.cu:183–187](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.0/aten/src/ATen/native/cuda/Unique.cu)、[UniqueCub.cu:59–172](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.0/aten/src/ATen/native/cuda/UniqueCub.cu)、[cub-RadixSortPairs.cu:19–50](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.0/aten/src/ATen/cuda/cub-RadixSortPairs.cu)及 [cub.cuh:34–41](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.0/aten/src/ATen/cuda/cub.cuh)。

**只有实际backend=native、没有自定义MemPool/allocator覆盖时**，该allocator路径才支持“不属于CUDA default async reservation”的结论；native普通分配进入cudaMalloc，backend选择可由环境切换到cudaMallocAsync。证据：[PyTorch v2.7.0 CUDACachingAllocator.cpp:830–849、:3674–3698](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.0/c10/cuda/CUDACachingAllocator.cpp)。native allocator与CUDA async pool不能仅凭“都是CUDA”而混计。

当前run.py:206–214继承环境但未固定/记录PYTORCH_CUDA_ALLOC_CONF；compare_hkv.py也没有查询实际allocator backend。因此它们**尚未建立这个前置事实**。后续启动时须在import Torch之前明确backend:native，并记录实际 `torch.cuda.memory.get_allocator_backend()` 与相关环境；仅记录拟设置字符串不足以取代实际backend。

FBGEMM carrier在构造/初始化阶段仍会运行外部native代码；本审计没有将其整个编译ELF的所有内部申请武断认证为零。对dual服务而言，它已在计时前被删除，只保留真实managed backing（compare_hkv.py:138–144）；之后不会调用native TBE forward。启动阶段的未知default-pool影响应由下面fresh-process setup快照排除，而不是假定不存在。Torch/H2D/index_select/CPU copy在上述native allocator条件下留在原Torch收费或host收费范围；pinned复用控制不改变dual服务调用图。

## 5. 新8MiB元数据不是这个例外

core merlin_hashtable.cuh:2417–2424因关闭flags和MEMORY_MODE而不激活此view。即使在其他合格单桶配置激活，:2442走allocator.alloc(Device)，经CountAllocator记录后最终cudaMalloc；不是dev_mem_pool async申请。不能把它并入dual的≤32MiB audit-only subtraction，也不能不计其Device请求字节。

## 6. 原/当前driver时序为什么不足以独立准入

- 原review13源码 `P/outputs/review-13-job-3706383-raw/source/ae1_batch_epoch.py:157`只在setup完成后记pool_before；`:274`每批先做epoch_metadata_host；`:338`只在全部批次/审计后记pool_after。
- 当前冻结driver也是setup后pool_before（compare_hkv.py:205）、每批observer（:338）、最终pool_after（:412）。它保留完整断言，但没有首个observer之前的service完成快照。
- 原common_condition分支还会主动调用epoch_size并要求已有pool reservation（旧源码:194–202）；当前domain.py:47拒绝该模式。不能用这类预先有pool的旧receipt替代fresh standalone归因。
- epoch_pool_state是只读属性读取，不会调用table.size；本次需要的快照必须用它，不能为“查看占用”先调用epoch_size、empty、load_factor或export而污染证据。

## 7. N5前的最小观察与准入条件

不需要新产品API或完整新框架。结合上面的闭合调用图，在已计划的fresh资格进程前段增加以下只读phase记录即可；不重置pool high、不trim pool、不删除原数值/掩码/驻留断言。两个原预算都覆盖，dual和dual-pinned各保留实际输出路线；可使用已有完整资格case，不增加独立N计数。

| 阶段 | 时点 | 判断 |
|---|---|---|
| A | 所有import/carrier建立与释放、HKV构造和Torch输出/score缓冲setup完成后；首个service/audit之前 | 实际backend=native；逻辑device0/UUID正确；default pool的reserved/used/high应为0。非零不能自动视为audit |
| B | 第一份完整原尺寸service返回并完成、全CPU bit/mask/inverse检查后，**第一次epoch_metadata_host之前** | A→B仍为0，覆盖实际unique/HKV/gather/upsert/完整CPU返回的lazy首用；此时没有调用size observer |
| C | 紧接同一份epoch_metadata_host完成后 | 初次pool增长在observer出现，high≤32MiB；CountAllocator申请仍按原公式收费。无需要求used-current为0，因为HKV MemoryPool会保留workspace |

A/B为0、C的来源与大小符合源证明，且同一最终build/allocator/配置的完整资格通过原budget guard后，可保留原dual扣除；后续N5继续运行原guard和所有oracles。源证明跨分布成立，因为相关host分配路由不依赖Uniform/Zipf/shift；资格仍按原矩阵实际跑，不能因归因通过而跳格。新增诊断若改变driver字节，必须用新实际source/build identity重新资格，不能继续沿用旧receipt。

若A已非零、B增长、实际backend不是native，或C超过32MiB：**暂不准入整个pool.high扣除**。先固定环境；仍有歧义时，仅做有界、单独标记NOT_QUALIFYING的no-observer诊断：按同样原尺寸/轨迹运行有限批次，保留完整CPU值检查，避免size/for_each/export等observer，记录setup→unique→native dual service→最终observer的pool状态。其目的只是定位分配，不能代替原资格、不能计N5或用于排名；原正式driver的断言不作 blanket removal。归因未闭合前不将service workspace冒充audit。不要为保住结果抬预算或改原收费模型。

## 精确driver身份与状态

冻结31文件tree SHA256：`6cd264b64b2cc04126c7779205817c8ddbbe36c202994e8ec2d967376f7312da`，算法同driver-review.md（路径排序后path+NUL+file_SHA+LF）。关键文件：

- compare_hkv.py：`bc394726c14058821c17d3b32825d2f022441528bb30f93ce89d7593773e1c31`
- epoch_bridge.cu：`3b01317aded49b06f412ca152a035069b262b606945de212f32f2020f926c740`
- hkv_bridge.cu：`828bd967b11b1bb7ad8815e4cba85594a96e1a77cb5a3fa99be50607e4f43f22`
- check_budget.py：`98122ead7d6129ea015a7f585ed0125b861451da841588e9af0c7b50f716d264`

P=`/mnt/unvme1/hrong/HKV-paper/.claude/tasks/hkv-pvldb-2318-revision-20261215/paper-revision`。本结论只处理32MiB原预算例外，不声称严格全局物理峰值。**SOURCE_VERDICT: CONDITIONALLY_SUPPORTED; RUNTIME_ATTRIBUTION: PENDING; runtime N=0。**
