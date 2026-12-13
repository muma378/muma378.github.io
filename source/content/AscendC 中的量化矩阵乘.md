---
title: AscendC 中的量化矩阵乘
tags:
  - kernel
  - ascend
  - quantization
date: 2026-12-13
---

最近在使用 torch_npu 时碰到一个奇怪的问题，在 MXFP8 小 K / M=1 下调用 quant_matmul 会误报矩阵和 scale 的转置布局不一致，然而实际上它们是相同的转置布局：[\[Bug\]: Ascend950 MXFP8 小 K / M=1 下 quant\_matmul 和 scaled\_mm 的 singleton scale 转置布局误判-pytorch-AtomGit](https://gitcode.com/Ascend/pytorch/issues/6181) 借着分析这个BUG的机会正好学习了下 AscendC 种量化矩阵乘的一些原理。

## 项目架构

op-plugin 是 torch_npu 的算子实现和适配层。它集成到 torch_npu，向上实现torch_npu.npu_quant_matmul、PyTorch 的 torch.\_scaled\_mm 等算子，向下调用 CANN 的 ACLNN 接口。

拿这次 PR 来说，调用链是：

```
torch_npu.npu_quant_matmul(...)
    → op-plugin 校验参数、处理 scale 的 stride 和 dtype
    → CANN 的 aclnnQuantMatmulV5 / aclnnQuantMatmulWeightNz
    → NPU 执行矩阵乘
```

这次 bug 就出在算子适配这一层。我们修改了传给 CANN 的 scale 描述和分组参数，所以实机验证时把改动的 C++ 文件重新编译、链接到 libtorch_npu.so，再从 Python 调公开算子。 算子调用代码

### quant_matmul

是矩阵乘的量化版，它的签名如下：
```cpp
at::Tensor npu_quant_matmul(
    const at::Tensor& x1,
    const at::Tensor& x2,
    const at::Tensor& scale,
    const c10::optional<at::Tensor>& offset,
    const c10::optional<at::Tensor>& pertoken_scale,
    const c10::optional<at::Tensor>& bias,
    c10::optional<int64_t> output_dtype,
    c10::optional<int64_t> x1_dtype,
    c10::optional<int64_t> x2_dtype,
    c10::optional<int64_t> pertoken_scale_dtype,
    c10::optional<int64_t> scale_dtype,
    c10::OptionalIntArrayRef group_sizes,
    const c10::optional<at::Tensor>& y_scale) {
```

这里面左矩阵 x1 通常表示激活，形状是 [M, K]，右矩阵 x2 表示权重，形状是[K, N]。x1 对应的缩放因子是 pertoken_scale，x2 对应的是 scale。这里的 scale/pertoken_scale 根据量化模式而决定shape。CANN 中的[量化模式](https://gitcode.com/cann/ops-math/blob/9.2.0/docs/zh/context/quant_mode_introduction.md)支持：
- **全量化**：一般是指对左、右矩阵均进行量化的模式，包括
    - pertensor-perchannel量化模式（简称T-C量化模式）
    - pertoken-perchannel量化模式（简称K-C量化模式）
    - pergroup-perblock量化模式（简称G-B量化模式）
    - pertensor-perchannel-pergroup量化模式（简称T-CG量化模式）
    - perblock-perblock量化模式（简称B-B量化模式）
- **伪量化**：一般是指对权重矩阵（weight）进行量化的模式，包括perchannel量化模式（简称C量化模式）。
- **MX量化（Microscaling Formats）**：指由开放计算项目（OCP）制定的低精度数据表示方式。属于pergroup量化模式，表示量化参数类型为FLOAT8_E8M0且gourp size为32的特例情况。
以 pergroup量化 举例：
![](images/ascendc/per-group-quantization.png)

## MX量化

这里出问题的是 MX量化这一分支（常用的MXFP4，MXFP8就属于该模式），它使用 pergroup量化，每个group 的 size 是32，意味着沿 K 轴每32个元素共享一个 **E8M0** scale。

在具体的layout上，**相邻两个 scale 放在最后一轴**，所以令 Kg = ceil(K/64)，省略 batch 维后：

| 张量                | 逻辑形状       | 每个 scale 的含义        |
| ----------------- | ---------- | ------------------- |
| 激活 pertoken_scale | [M, Kg, 2] | 一个 token 的一组 32 个元素 |
| 权重 scale          | [Kg, N, 2] | 一个输出通道的一组 32 个元素    |

K=32 时只使用最后一轴的第一个位置，K=64 时两个都用。

> （因）尾维 2 来自昇腾 950 的 Cube MX 矩阵乘约束。 底层 MmadMx 要求传入的 K 是 64 的倍数，而 MXFP8 沿 K 每 32 个元素共享一个 E8M0 scale。所以每段 64 个 K 元素固定对应 64 / 32 = 2 个 scale。[Ascend C MmadMx 文档](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/MmadMx.html) 

> （果）这个 2 也体现在 **Cube 读取 scale** 的布局里。左矩阵的 scale 在 L0A_MX 中按 16 × 2 的小块存储，16 是 M 方向的行数。右矩阵的 scale 在 L0B_MX 中按 2 × 16 存储，16 是 N 方向的列数。两边的 2 都是 沿 K 相邻的两个 scale。CANN 的 ND 接口把这两个 scale 放到最后一维，于是左侧是 [M, ceil(K/64), 2]，右侧是 [ceil(K/64), N, 2]。


![](images/ascendc/mx-scale-layout.png)


即使是同一种量化方式，底层的数据布局也会差别。

## 数据布局

关于 AscendC 上数据布局的基础知识参考 [[数据布局和分形]]，这里可以简要归纳为之所以有不同的布局是为了适配不同的硬件，举个例子，在GM中由于是一块完整的内存，可以采用最常见的一维布局，即 `ND`。但是 CUBE 核，使用L0A加载左矩阵，L0B加载右矩阵，设计的本质就是为了对矩阵做**分块（tile）乘**，所以使用分块排列天然地适合。在做矩阵乘时，左矩阵是按行读，右矩阵是按列读，所以L0A上块内元素按行优先排列，L0B上按列优先排列。
而外层分块排列上既可以沿K轴计算，先完成一个C分形，再计算下一个C分形（即 zZ 和 nN）。也可以固定K轴，同时更新多个C分形。如下：

```bash
     ┌─────┐
     │ A00 │      ┌─────┬─────┐
     ├─────┤  ×   │ B00 │ B01 │
     │ A10 │      └─────┴─────┘
     └─────┘
                    ↓
        ┌─────────┬─────────┐
        │ A00·B00 │ A00·B01 │
        ├─────────┼─────────┤
        │ A10·B00 │ A10·B01 │
        └─────────┴─────────┘
```

并且这样有更好数据复用性（否则B矩阵要多一倍的读取）。因此对于A矩阵采用NZ，B矩阵采用ZN更加合适（这也是950DT才改的）。另外很多时候矩阵乘的结果是下一个矩阵乘的A矩阵，为了方便从L0C搬运到L0A，所以L0C也推荐是NZ布局。
为了从L1上搬运tile到L0A和L0B上更方便，所以官方推荐的是NZ布局，但是也可以将权重（通常就是B矩阵）提前转换成ZN布局，方便搬运。如下是常见的布局及典型用途：

| Layout | 外层分块排列 | 块内元素排列 | 典型用途                  |
| ------ | ------ | ------ | --------------------- |
| ND     | 不分块    | 行优先    | GM 普通 Tensor          |
| NZ     | 列优先    | 行优先    | L1、L0C、预处理权重          |
| ZZ     | 行优先    | 行优先    | A2/A3 的 L0A、MX ScaleA |
| ZN     | 行优先    | 列优先    | L0B                   |
| NN     | 列优先    | 列优先    | MX ScaleB             |
综合起来：
```
              GM
       ┌───────────────┐
       │  ND / NZ / ZN │
       └───────┬───────┘
               │
               │ MTE2
               │ 搬运 + 必要的格式转换
               ▼
       ┌───────────────┐
       │      L1       │
       │               │
       │   大 Tile     │
       │   分形布局    │
       └───┬───────┬───┘
           │       │
           │ MTE1  │
           │ 分形搬运
           ▼       ▼
      ┌───────┐ ┌───────┐
      │  L0A  │ │  L0B  │
      │  NZ   │ │  ZN   │
      │小 Tile│ │小 Tile│
      └───┬───┘ └───┬───┘
          │         │
          ▼         ▼
       ┌───────────────┐
       │     Cube      │
       │     Mmad      │
       └───────┬───────┘
               ▼
       ┌───────────────┐
       │   L0C (NZ)    │
       │   累加结果    │
       └───────┬───────┘
               │ Fixpipe
               ▼
           GM / L1
```

### Scale 的数据布局

考虑到量化矩阵乘的场景，除了激活矩阵A和权重矩阵B，还需要搬运和存储Scale矩阵。Scale矩阵在950DT中有单独的硬件 L0A_MX 和 L0B_MX，每个4KB，我们刚才说过MX中每32个元素使用一个E8M0的scale，AscendC 的 [MmadMx](https://asc.gitcode.com/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/MmadMx.html) 中据此规定了每个矩阵分形的大小和布局：

| 数据           | 逻辑 Shape    | L1 典型物理布局 | L0 物理布局 | 分形大小（MXFP8） |
| ------------ | ----------- | --------- | ------- | ----------- |
| Activation A | `[M, K]`    | NZ        | NZ      | 16×32       |
| Weight B     | `[K, N]`    | NZ 或 ZN   | ZN      | 32×16（L0B）  |
| ScaleA       | `[M, K/32]` | **ZZ**    | **ZZ**  | 16×2        |
| ScaleB       | `[K/32, N]` | **NN**    | **NN**  | 2×16        |
| Output C     | `[M, N]`    | —         | NZ      | 16×16       |

这里稍微有点反直觉的是，ScaleA/ScaleB 应该和对应的 A/B 矩阵采用相同的布局才是最合理的——即每读取2个矩阵A的tile，对应1个ScaleA的tile正好完成缩放。但实际上950DT没有这么设计，没有说明原因。猜测的原因可能是：
1. 首先，Scale 和 主矩阵 使用了不同的读取指令，一个是 `asc_copy_l12l0a` 一个是 `asc_copy_l12l0a_mx`，很可能对应不同的读取路径。这也意味着，如果 Scale 能够提前读取、暂存和分发，那么 **Scale 的物理读取顺序就不需要与 A 的物理读取顺序完全一致，只需要在计算时正确匹配。**
2. 由于Scale只有主矩阵数据量的 1/32，这么小的数据量很可能没有必要优化为主矩阵的流式读取方式；

至于具体如何读取和缩放的实现不清楚，这次op-plugin调用的 CANN 的 cann/ops-nn 中的  aclnnQuantMatmulV5（quant_batch_matmul_v4/op_host/op_api/aclnn_quant_matmul_v5.cpp）和 aclnnQuantMatmulWeightNz（quant_batch_matmul_v3/op_api/aclnn_quant_matmul_weight_nz.cpp）实际上也只是完成了数据布局，把 FP8 操作数和 E8M0 scale 分别送进 Cube，由一条 MmadMx 指令完成缩放和乘加，累加结果是 FP32。

```
                       L1 Buffer
                         512 KB
                            │
                          MTE1
          ┌─────────┬───────┴──────┬─────────┐
          ▼         ▼              ▼         ▼
     ┌────────┐ ┌────────┐    ┌────────┐ ┌────────┐
     │  L0A   │ │ L0A_MX │    │  L0B   │ │ L0B_MX │
     │ 64 KB  │ │  4 KB  │    │ 64 KB  │ │  4 KB  │
     │   NZ   │ │   ZZ   │    │   ZN   │ │   NN   │
     └────┬───┘ └────┬───┘    └────┬───┘ └────┬───┘
          │          │             │          │
          └──────────┴──────┬──────┴──────────┘
                            ▼
                     ┌────────────┐
                     │    Cube    │
                     │   MmadMx   │
                     └──────┬─────┘
                            ▼
                     ┌────────────┐
                     │    L0C     │
                     │   256 KB   │
                     └────────────┘
```

那 ScaleND 和 ScaleNZ 到底控制的是什么？

实际上 ScaleND 和 ScaleNZ 主要描述 Scale 在 GM（Global Memory）中的存储格式，而 ZZ 和 NN 描述 Scale 在 Cube 计算路径上所要求的物理布局。ScaleND 和 ND 一样，是最直观的布局，相应的，ScaleNZ 就是最高效的。**ScaleNZ 实际上就是提前在 GM 中将 Scale 排列成 Cube 所需要的分形格式，从而避免每次 Matmul 都在 GM → L1 搬运过程中进行格式转换。** 它优化的主要是 MTE2 阶段，而不是 MTE1 或 Cube 计算阶段。

这个 ScaleNZ 的布局稍微有点复杂，我们先看看ScaleND：

假设 Weight 按照 `[K, N]` 的逻辑顺序保存，N=64，K=128：

$scale.shape = [4, 64]$

为了满足我们最开始说的要求K按64对齐，将相邻的两个Scale组织到一起就变成了：

$scale.shape = [2, 64, 2]$

即 [K/64, N, 2]。这种布局导致实际搬运的时候会产生很多麻烦，因为每个分形是按照 [16, 2] 组织的，对应的正好是主矩阵的两个 [32, 16] 的tile，如果主矩阵是沿K轴搬运，那么对应的scale就要跨越4个tile，去搬运当前固定N轴上的下一个K轴上的tile。 而 ScaleNZ 采用了更贴近L1存储的布局—— $[ceil(N/16), ceil(K/64), 16, 2]$ ，带入上述值：

```
scale.logical_shape  = [2, 64, 2]
scale.physical_shape = [4, 2, 16, 2]
```

这种布局使得每次搬运N个 [16, 2] 的tile正好对应我们上面说的MX的分形，而这种布局站在 [K/32, N] 的逻辑视角看，正好是NN。
需要注意的是，无论 `ScaleND` 还是 `ScaleNZ` 改变的都是底层的物理布局，对于右矩阵的Scale，其逻辑shape是 [Kg, N, 2] （Kg=K/64），但 ScaleND 下对于转置过weight，其逻辑 shape会变成 [N, Kg, 2] 

| 属性              | ScaleND（B 不转置） | ScaleND（B 转置）  | ScaleNZ           |
| --------------- | -------------- | -------------- | ----------------- |
| 数学语义 Shape      | `[K/32, N]`    | `[K/32, N]`    | `[K/32, N]`       |
| 原始 Shape        | `[Kg, N, 2]`   | `[N, Kg, 2]`   | `[Kg, N, 2]`      |
| 底层物理 Shape      | `[Kg, N, 2]`   | `[N, Kg, 2]`   | `[N1, Kg, 16, 2]` |
| 逻辑 Stride（典型情况） | `(N×2, 2, 1)`  | `(2, Kg×2, 1)` | `(N×2, 2, 1)`     |
| 是否应随 Weight 转置  | 是              | 是              | **否**             |
| 是否提前分形          | 否              | 否              | 是                 |
| L1 最终布局         | NN             | NN             | NN                |
数据流图如下：
```
                BScale 数学语义
                   [K/32, N]
                       │
                算子逻辑 Shape
                   [Kg, N, 2]
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
    ScaleND        ScaleND         ScaleNZ
    非转置          转置
 [Kg, N, 2]     [N, Kg, 2]   [N1, Kg, 16, 2]
        │              │              │
        │ 格式转换      │ 格式转换      │ 分形搬运
        ▼              ▼              ▼
 ┌─────────────────────────────────────────┐
 │              L1：NN                     │
 │        [N1_tile, Kg_tile, 16, 2]         │
 └─────────────────────┬───────────────────┘
                       ▼
                  L0B_MX：NN
                       │
                       ▼
                     Cube
```


Weight 也有类似的布局 `WeightNZ`。但物理轴顺序并不相同：

| 属性        | WeightNZ          | ScaleNZ         |
| --------- | ----------------- | --------------- |
| 语义 Shape  | `[64, 128]`       | `[64, 4]`       |
| 分形大小      | 16×32             | 16×2            |
| 物理 Shape  | `[4, 4, 16, 32]`  | `[4, 2, 16, 2]` |
| 物理轴顺序     | `[K1,N1,N0,K0]`   | `[N1,K1,N0,K0]` |
| 连续 Stride | `(2048,512,32,1)` | `(64,32,2,1)`   |
| 最外层排列维度   | K                 | N               |
| 单个分形大小    | 512 B             | 32 B            |
| 总大小       | 8192 B            | 256 B           |

>写到这里，渐渐发现其实不同的布局和音频、视频不同的格式是一回事，都是解决数据怎么排列最优的问题。不过一个解决的是数据损失和体积的平衡，一个是解决硬件利用效率的问题。

## 根因定位

回到这次出现问题的地方，在送到 MmadMx 指令之前，要求判断主矩阵 x 和 scale 都是相同的转置方向。而判断矩阵是否转置过的逻辑是 is_transpose_certain_two_dims：

$stride[d+1] == stride[d]×size[d]$ 

这是因为在 pytorch 里，调用了 `.transpose(0, 1)` 只是改变了tensor的元信息——shape和stride（步长），并不会真正地搬运数据。按照上面N=64，K=128的例子，$x2.shape=[128, 64]$ ，而 $x2Scale.shape=[2, 64, 2]$ （逻辑shape按 [Kg, N, 2]），$x2Scale.stride=[128, 2, 1]$
如果 x2Scale 转置过就变成 [64, 2, 2]，stride 变成 [2, 128, 1] （底层物理布局未变）。原来的 $2\times128\ne2$ 变成 $64\times2=128$ ，说明这个等式是work的。

但是当K<= 64时，`x.size(0)=1`，对于转置过的weight_scale [64, 1, 2]，由于第二维只能取0，所以即使转回 [1, 64, 2] 后**调 .contiguous()**，pytorch 还是会保留原视图的stride [2, 2, 1]，不会变成 [128, 2, 1]，这导致 $1\times2=2$ ，判断为转置，但 weight 矩阵不会碰到这个问题（K!=1），又判断为未转置，导致这里误判。

激活侧在 M=1 时也会遇到同类歧义。 

修复分两步：E8M0 MX 的比较轴长度为 1 时，跳过前端的转置一致性判断。传给 CANN 前，再按矩阵的实际布局调整 ND scale 视图的单轴 stride，因为 CANN 也会用 stride 判断布局。这一步只改视图元数据，无需拷贝。

# 参考
- [ops-math/docs/zh/context/quant\_mode\_introduction.md-代码预览-ops-math:基于 CANN 的数学类算子库项目 - AtomGit](https://gitcode.com/cann/ops-math/blob/9.2.0/docs/zh/context/quant_mode_introduction.md)
