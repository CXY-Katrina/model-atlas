Document-Kind: model-knowledge
Authoring: agent-generated, source-grounded
Model: Hy4-flash-FP8
Source-Revisions: vLLM 926b9ba5d15215e54fb0f928b00008a3b7f8159d; HF 8ae0de2741c06143d5f6132f980c52cc46abf287
Content-Status: draft

# 总览、层与子模块

主页面采用与HY4相同的原生GraphSurface、Tensor、Op和详情交互。总览中的模块卡片直接打开对应子图；OP悬停预览、点击固定右侧说明。返回总览、模块前进/后退和按结构类型分组的导航保留探索上下文；具体层号在Decoder下拉选择中切换。原来的Archify独立交付图保留在“独立图示”弹窗，作为较粗粒度的补充视图；没有改写其交付字节。

## 沿主路径阅读

1. 文本embedding与可选视觉embedding合流；iHC入口将单流准备为四流。视觉tower独立于文本主干。
2. Decoder内部按层循环。Engram仅在0-based L1/11/21/31更新四流，其余层跳过；图中直接入口与条件支路代表条件选择，不是额外相加一次。
3. attention hc_pre归约并归一化。根据layer_types运行DSA或SWA，两者互斥，不是并行执行后相加。
4. 所选attention输出经过自己的output norm，然后hc_post写回四流；MLP hc_pre再归约并做输入norm。
5. L0使用Dense FFN；L1–41使用latent MoE。MLP output norm后，hc_post写回四流，进入下一层。
6. 42层之后hc_head归约并做final norm，产生明确的`Z_target[T,3072]`张量。这个张量一支送LM head生成logits，另一支供DFly融合anchor；DFly还读取指定DSA层的KV/索引。logits分支不连向DFly。

## 模块连接

| 子图 | 输入来自 | 输出去向 / 下一步 |
| --- | --- | --- |
| 视觉 | 图像/视频处理器与patch网格 | merger输出3072维，替换文本视觉占位位置 |
| Engram | 原始token及lookback，指定层四流hidden | 当前层attention hc_pre之前的更新hidden |
| Decoder / iHC | embedding入口或前一层四流hidden | 下一层四流；最后一层送hc_head |
| DSA / IndexPool | attention归约输入；positions / 分页元数据 | gate、o_proj和output norm后的输出送attention hc_post |
| SWA | attention归约输入；窗口元数据与滑动缓存 | output norm后的输出送attention hc_post |
| Latent MoE | MLP hc_pre归约且norm后的X | routed与shared相加，output norm后送MLP hc_post |
| DFly | anchor、目标hidden、L25/29/33/37/41的KV/索引 | 草稿候选交目标模型验证；Ascend教程为独立说明卡 |

DSA子图分开显示主MLA缓存、Indexer组key/tail缓存和候选位置索引；索引连线表示元数据依赖，不增加物理gather。MoE子图保留router、routed down、专家、routed up、shared与最终合流。所有OP公式及固定源码见同目录的formulas、symbols、implementation和evidence。

SWA子图也显示QKV准备、窗口索引、MLA和输出gate各自的输入；gate明确读取同一个子块X。重复标注X不表示内存拷贝。缓存写入/读取的真实执行边界仍在MLA调用内，图示是数学依赖分解。

原生图节点/边定义位于`app/models/hy4-flash/canvas.ts`；复合算子说明位于`content.json`。张量与模块卡片是解释层级，不保证每张卡片对应一个独立kernel。42层的类型直接读取固定checkpoint配置。

## 右侧说明

I/O页沿用HY4/MiniMax M3的binding-list、binding-weight、output-binding卡片样式，分开呈现数据输入、checkpoint权重输入与输出去向；权重保留真实代表层key。Engram原理按hash、lookup和update分别补充，公式页解释每头768维、16头、四份K及共享V，以及动态门与逐通道hc_scale相加的更新方式。动态门本身位于0到1，但总更新系数不受此范围限制。
