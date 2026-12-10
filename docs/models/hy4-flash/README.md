Document-Kind: model-knowledge
Authoring: agent-generated, source-grounded
Model: Hy4-flash-FP8
Source-Revisions: vLLM 926b9ba5d15215e54fb0f928b00008a3b7f8159d; HF 8ae0de2741c06143d5f6132f980c52cc46abf287; Ascend 4140ea23b729adf2a11b535f9e913c9700088469
Content-Status: draft

# HY4-Flash

[总览到子模块的阅读与导航](navigation.md)：按HY4原生画布模式，点模块展开，点OP固定说明；42层导航展示DSA/SWA与Engram所在层。

范围：公开FP8多模态checkpoint，NVIDIA源码实现；Ascend仅固定教程部署语义。未做运行时推理/性能实测，不将CUDA kernel等同NPU实现。

[结构](architecture.md) · [公式](formulas.md) · [符号](symbols.md) · [实现](implementation.md) · [证据](evidence.md)

- 模型总览：42层混合注意力语言主干，视觉与条件记忆支路，以及可选DFly草稿。
- Decoder / iHC：每个子块前归约四流，子块输出后重新写回；Flash增加sandwich norm。
- DSA / IndexPool：12个DSA层使用4-token gated pooling，选择历史组并展开，而非旧HY4逐token细选。
- SWA 滑窗注意力：30层只看最近512个可见位置，仍使用latent512+位置64缓存。
- Latent MoE：Flash是512选16，routed分支先降到1536维；shared仍在3072维输入上计算。
- Engram 条件记忆：原始token的2/3-gram哈希查表，在指定Decoder之前更新iHC流。
- 视觉与多模态入口：所选权重是ForConditionalGeneration，需展示视觉路径与文本合流。
- DFly 草稿 / Ascend 说明：checkpoint含5层DFly，不是旧模型的1层MTP；主干num_nextn_predict_layers=0不表示无草稿。

图示源在diagrams/，同名HTML由Archify生成并在页面iframe使用，节点ID与OP一致。
